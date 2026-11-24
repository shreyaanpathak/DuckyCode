//! Overnight mode: a time-budgeted, unattended run.
//!
//! The user gives a task and a time budget (e.g. "while I sleep, 9 hours"). DuckyCode measures the machine, estimates
//! how fast each candidate model would run on it, and picks the largest one expected to finish within the budget,
//! even one far bigger than the machine's memory, read from the SSD. It then runs unattended, checkpointing its
//! output (and the model's cached state) so it can resume if interrupted, and saves the result. In the morning the
//! editor replays it at human pace, with the same narration, typing and interruptions as a live session.
//!
//!   duckycode overnight --task "..." --repo DIR --hours 9 --catalog models.json --out DIR [--tokens N]
//!                       [--server URL] [--resume] [--plan-only] [--ram-gib G] [--ssd-gibps S]

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::info;

use crate::inference::{self, comment, messages, Session};

/// A model DuckyCode could run: its size, and the expert bytes one token reads.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Candidate {
    pub name: String,
    /// GGUF file (first shard), for launching it and for measuring the SSD.
    pub path: String,
    /// Total size, GiB.
    pub total_gib: f64,
    /// Weights every token uses (attention, embeddings, shared), kept on the GPU, GiB.
    pub dense_gib: f64,
    /// Expert weights one token reads, GiB (active experts per token x expert size, summed over layers).
    pub active_expert_gib: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Machine {
    pub ram_gib: f64,
    pub ssd_gibps: f64,
    pub ram_gibps: f64,
}

/// Expected decode speed of a model on a machine, tokens/s. The expert cache gets the RAM left after the OS and
/// apps; its hit rate as a function of the share of experts it holds follows hit = share^0.35, fitted to the
/// measured Qwen3-235B runs (about 14% of the experts cached -> 55-60% of expert reads hit). Misses come from the SSD.
pub fn estimate_tps(c: &Candidate, m: &Machine, reserve_gib: f64) -> f64 {
    let experts_gib = (c.total_gib - c.dense_gib).max(0.01);
    let cache = (m.ram_gib - reserve_gib).max(0.0);
    let share = (cache / experts_gib).clamp(0.0, 1.0);
    let hit = share.powf(0.35);
    let compute = c.active_expert_gib / m.ram_gibps + 0.05;
    let ssd = c.active_expert_gib * (1.0 - hit) / m.ssd_gibps.max(0.01);
    1.0 / (compute + ssd)
}

/// The largest model expected to produce `tokens` within `budget` (with a 20% safety margin), and every estimate.
pub fn choose(cands: &[Candidate], m: &Machine, budget: Duration, tokens: usize, reserve_gib: f64)
    -> (Option<Candidate>, Vec<(String, f64, f64)>) {
    let mut table = Vec::new();
    let mut best: Option<Candidate> = None;
    for c in cands {
        let tps = estimate_tps(c, m, reserve_gib);
        let hours = tokens as f64 / tps / 3600.0;
        table.push((c.name.clone(), tps, hours));
        if tps * budget.as_secs_f64() * 0.8 >= tokens as f64
            && best.as_ref().map_or(true, |b| c.total_gib > b.total_gib) {
            best = Some(c.clone());
        }
    }
    (best, table)
}

/// Interactive mode: given the machine (its RAM above all), the largest model whose expected speed reaches the
/// target rate (with a 10% margin). The RAM goes to the model; the engine's controller only keeps it on target at
/// run time (giving memory back when other programs need it). Returns the choice and every estimate.
pub fn choose_for_rate(cands: &[Candidate], m: &Machine, target_tps: f64, reserve_gib: f64)
    -> (Option<Candidate>, Vec<(String, f64)>) {
    let mut table = Vec::new();
    let mut best: Option<Candidate> = None;
    for c in cands {
        let tps = estimate_tps(c, m, reserve_gib);
        table.push((c.name.clone(), tps));
        if tps * 0.9 >= target_tps && best.as_ref().map_or(true, |b| c.total_gib > b.total_gib) {
            best = Some(c.clone());
        }
    }
    (best, table)
}

/// `duckycode pick --target-tps T --catalog FILE [--ram-gib G] [--ssd-gibps S]`: prints the largest model for the
/// target speed on this machine, then its path on the last line (for launch scripts).
pub fn pick_main(argv: &[String]) -> Result<()> {
    let (mut target, mut catalog, mut ram, mut ssd) = (1.0f64, None::<PathBuf>, None::<f64>, None::<f64>);
    let mut it = argv.iter();
    while let Some(k) = it.next() {
        let mut v = || it.next().cloned().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--target-tps" => target = v()?.parse()?,
            "--catalog" => catalog = Some(PathBuf::from(v()?)),
            "--ram-gib" => ram = Some(v()?.parse()?),
            "--ssd-gibps" => ssd = Some(v()?.parse()?),
            other => bail!("unknown option {other}"),
        }
    }
    let cands: Vec<Candidate> = serde_json::from_str(&std::fs::read_to_string(catalog.context("--catalog is required")?)?)?;
    let largest = cands.iter().max_by(|x, y| x.total_gib.total_cmp(&y.total_gib));
    let machine = Machine {
        ram_gib: ram.unwrap_or_else(mem_total_gib),
        ssd_gibps: ssd.or_else(|| largest.and_then(|c| measure_ssd(&c.path))).unwrap_or(3.0),
        ram_gibps: 50.0,
    };
    let (best, table) = choose_for_rate(&cands, &machine, target, 6.0);
    println!("machine: {:.0} GiB RAM, SSD {:.1} GiB/s; target {target:.2} tok/s", machine.ram_gib, machine.ssd_gibps);
    for (name, tps) in &table {
        println!("  {name:32} ~{tps:.2} tok/s{}", if best.as_ref().map(|b| &b.name) == Some(name) { "   <- chosen" } else { "" });
    }
    match best {
        Some(b) => { println!("{}", b.path); Ok(()) }
        None => bail!("no model in the catalog reaches {target} tok/s on this machine"),
    }
}

fn mem_total_gib() -> f64 {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemTotal:")).map(str::to_string))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        .map(|kb| kb / 1048576.0)
        .unwrap_or(16.0)
}

/// Read speed of the drive holding `file`: 1 GiB in 4 MiB reads from the middle of the file. (A file already in
/// the OS cache reads faster than the SSD, so pass --ssd-gibps to override.)
fn measure_ssd(file: &str) -> Option<f64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(file).ok()?;
    let len = f.metadata().ok()?.len();
    let start = len / 3;
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = vec![0u8; 4 << 20];
    let (t0, mut got) = (Instant::now(), 0u64);
    while got < (1u64 << 30) {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        got += n as u64;
    }
    Some(got as f64 / 1073741824.0 / t0.elapsed().as_secs_f64())
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct State {
    task: String,
    repo: String,
    model: String,
    language: Option<String>,
    path: Option<String>,
    tokens: usize,
    target_tokens: usize,
    done: bool,
    elapsed_secs: f64,
    estimated_tps: f64,
    checkpoints: usize,
    resumed: usize,
}

/// The repository as a session: the first source file is "open", the rest are context (like the editor does).
fn repo_session(task: &str, repo: &Path) -> Result<Session> {
    let mut files = Vec::new();
    let mut stack = vec![repo.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
            let p = e?.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                if !name.starts_with('.') && !matches!(name, "node_modules" | "target" | "__pycache__" | "dist" | "build") {
                    stack.push(p);
                }
            } else if let Ok(text) = std::fs::read_to_string(&p) {
                if text.len() < 12000 && !text.trim().is_empty() {
                    let rel = p.strip_prefix(repo).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    files.push(vscode_bridge::RepoFile { path: rel, text });
                }
            }
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    // the "open" file: a source file, preferably not a test
    let is_source = |p: &str| [".py", ".rs", ".ts", ".js", ".go"].iter().any(|e| p.ends_with(e));
    let is_test = |p: &str| {
        let name = p.rsplit('/').next().unwrap_or(p);
        p.starts_with("tests/") || p.starts_with("test/") || p.contains("/tests/") || name.starts_with("test_")
            || name.ends_with("_test.py") || name.contains(".test.") || name.contains(".spec.")
    };
    // prefer a source file the task names, then the largest non-test source file
    let named = files.iter().position(|f| is_source(&f.path) && task.contains(f.path.as_str()));
    let largest = files.iter().enumerate()
        .filter(|(_, f)| is_source(&f.path) && !is_test(&f.path))
        .max_by_key(|(_, f)| f.text.len()).map(|(i, _)| i);
    let open = named.or(largest)
        .or_else(|| files.iter().position(|f| is_source(&f.path)))
        .unwrap_or(0);
    let first = if files.is_empty() { None } else { Some(files.remove(open)) };
    let language = first.as_ref().and_then(|f| match f.path.rsplit('.').next()? {
        "py" => Some("python"), "rs" => Some("rust"), "ts" => Some("typescript"), "js" => Some("javascript"),
        "go" => Some("go"), _ => None,
    }).map(str::to_string);
    let text = first.as_ref().map(|f| f.text.clone());
    Ok(Session {
        request: task.to_string(),
        cursor: text.as_ref().map(|t| format!("line {} of the file shown (end of file)", t.lines().count() + 1)),
        context: text,
        language,
        path: first.map(|f| f.path),
        files,
        ..Default::default()
    })
}

struct Args {
    task: String,
    repo: PathBuf,
    hours: f64,
    tokens: usize,
    catalog: Option<PathBuf>,
    out: PathBuf,
    server: Option<String>,
    resume: bool,
    plan_only: bool,
    ram_gib: Option<f64>,
    ssd_gibps: Option<f64>,
    checkpoint_secs: u64,
}

fn parse(args: &[String]) -> Result<Args> {
    let mut a = Args {
        task: String::new(), repo: PathBuf::from("."), hours: 8.0, tokens: 4000, catalog: None,
        out: PathBuf::from("duckycode-overnight"), server: None, resume: false, plan_only: false,
        ram_gib: None, ssd_gibps: None, checkpoint_secs: 300,
    };
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let mut v = || it.next().cloned().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--task" => a.task = v()?,
            "--repo" => a.repo = PathBuf::from(v()?),
            "--hours" => a.hours = v()?.parse()?,
            "--tokens" => a.tokens = v()?.parse()?,
            "--catalog" => a.catalog = Some(PathBuf::from(v()?)),
            "--out" => a.out = PathBuf::from(v()?),
            "--server" => a.server = Some(v()?),
            "--ram-gib" => a.ram_gib = Some(v()?.parse()?),
            "--ssd-gibps" => a.ssd_gibps = Some(v()?.parse()?),
            "--checkpoint-secs" => a.checkpoint_secs = v()?.parse()?,
            "--resume" => a.resume = true,
            "--plan-only" => a.plan_only = true,
            other => bail!("unknown option {other}"),
        }
    }
    Ok(a)
}

pub async fn main(argv: &[String]) -> Result<()> {
    let a = parse(argv)?;
    std::fs::create_dir_all(&a.out)?;
    let state_path = a.out.join("state.json");
    let raw_path = a.out.join("raw.txt");
    let budget = Duration::from_secs_f64(a.hours * 3600.0);

    // 1. pick the model (unless resuming, which keeps the model it started with)
    let cands: Vec<Candidate> = match &a.catalog {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        None => Vec::new(),
    };
    let largest = cands.iter().max_by(|x, y| x.total_gib.total_cmp(&y.total_gib));
    let machine = Machine {
        ram_gib: a.ram_gib.unwrap_or_else(mem_total_gib),
        ssd_gibps: a.ssd_gibps.or_else(|| largest.and_then(|c| measure_ssd(&c.path))).unwrap_or(3.0),
        ram_gibps: 50.0,
    };
    let (best, table) = choose(&cands, &machine, budget, a.tokens, 6.0);
    println!("machine: {:.0} GiB RAM, SSD {:.1} GiB/s; budget {:.1} h for ~{} tokens", machine.ram_gib, machine.ssd_gibps, a.hours, a.tokens);
    for (name, tps, hours) in &table {
        println!("  {name:32} ~{tps:.2} tok/s -> ~{hours:.1} h{}", if best.as_ref().map(|b| &b.name) == Some(name) { "   <- chosen" } else { "" });
    }
    if a.plan_only {
        return Ok(());
    }

    // 2. the session (fresh, or resumed from the checkpoint)
    let mut state: State = if a.resume {
        serde_json::from_str(&std::fs::read_to_string(&state_path).context("no checkpoint to resume")?)?
    } else {
        State {
            task: a.task.clone(),
            repo: a.repo.to_string_lossy().to_string(),
            model: best.as_ref().map(|b| b.name.clone()).unwrap_or_else(|| "server".into()),
            target_tokens: a.tokens,
            estimated_tps: best.as_ref().map(|b| estimate_tps(b, &machine, 6.0)).unwrap_or(0.0),
            ..Default::default()
        }
    };
    let mut session = repo_session(&state.task, Path::new(&state.repo))?;
    state.language = session.language.clone();
    state.path = session.path.clone();
    let c = comment(session.language.as_deref());
    let mut raw = if a.resume { std::fs::read_to_string(&raw_path).unwrap_or_default() } else { format!("{c} plan:") };
    if a.resume {
        state.resumed += 1;
        println!("resuming after {} tokens ({:.0} s so far)", state.tokens, state.elapsed_secs);
    }

    // 3. generate, checkpointing the output and the model's cached state
    let url = a.server.clone().unwrap_or_else(|| crate::config::Config::from_env().server_url);
    let slot_name = format!("overnight-{}.bin", std::process::id());
    if a.resume {
        let _ = inference::slot_file(&url, "restore", "overnight-latest.bin").await;
    }
    let client = inference::client()?;
    let t0 = Instant::now();
    let base_elapsed = state.elapsed_secs;
    let mut last_ckpt = Instant::now();
    let mut continued = 0;
    while !state.done && state.tokens < state.target_tokens {
        // the session's assistant prefill is everything produced so far
        session.kept = String::new();
        let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<String>();
        let (st_tx, mut st_rx) = mpsc::channel(64);
        tokio::spawn(async move { while st_rx.recv().await.is_some() {} });
        let msgs = messages(&session, &raw);
        let remaining = (state.target_tokens - state.tokens).max(1) as u32;
        let stream = inference::stream_chat(&client, &url, msgs, remaining.min(2048), tok_tx, st_tx);
        let collect = async {
            let (mut n, mut out_of_time) = (0usize, false);
            while let Some(tok) = tok_rx.recv().await {
                raw.push_str(&tok);
                n += 1;
                state.tokens += 1;
                if last_ckpt.elapsed() >= Duration::from_secs(a.checkpoint_secs) {
                    state.elapsed_secs = base_elapsed + t0.elapsed().as_secs_f64();
                    let _ = std::fs::write(&raw_path, &raw);
                    let _ = std::fs::write(&state_path, serde_json::to_string_pretty(&state).unwrap_or_default());
                    state.checkpoints += 1;
                    last_ckpt = Instant::now();
                    println!("checkpoint: {} tokens, {:.2} tok/s", state.tokens, state.tokens as f64 / (base_elapsed + t0.elapsed().as_secs_f64()).max(1e-9));
                }
                if base_elapsed + t0.elapsed().as_secs_f64() > budget.as_secs_f64() {
                    out_of_time = true;
                    break;
                }
            }
            (n, out_of_time)
        };
        let (res, (n, out_of_time)) = tokio::join!(stream, collect);
        res?;
        // the model saves its cached state too, so a resume does not recompute the prompt
        let _ = inference::slot_file(&url, "save", &slot_name).await;
        let _ = inference::slot_file(&url, "save", "overnight-latest.bin").await;
        if !out_of_time && (n == 0 || (n as u32) < remaining.min(2048)) {
            state.done = true;   // the model finished (closed its output) before the token limit
            // ...but if the task names a file it never worked in, carry on there (as a live session does)
            if continued < 2 {
                if let Some(path) = crate::pacer::unvisited_file(&session, &raw) {
                    let nl = if raw.ends_with('\n') { "" } else { "\n" };
                    raw.push_str(&format!("{nl}{c} narrate: Now over to {path}.\n@@ open {path}\n"));
                    println!("the task also names {path}: continuing there");
                    continued += 1;
                    state.done = false;
                }
            }
        }
        if base_elapsed + t0.elapsed().as_secs_f64() > budget.as_secs_f64() {
            println!("time budget used up");
            break;
        }
    }
    state.elapsed_secs = base_elapsed + t0.elapsed().as_secs_f64();
    std::fs::write(&raw_path, &raw)?;
    std::fs::write(&state_path, serde_json::to_string_pretty(&state)?)?;
    info!("overnight run: {} tokens in {:.0} s", state.tokens, state.elapsed_secs);
    println!("done: {} tokens in {:.0} s ({:.2} tok/s), finished: {}; result in {}",
        state.tokens, state.elapsed_secs, state.tokens as f64 / state.elapsed_secs.max(1e-9), state.done, a.out.display());
    Ok(())
}

/// For the editor: the saved session and output of an overnight run, to replay at human pace.
pub fn load_replay(dir: &Path) -> Result<Session> {
    let state: State = serde_json::from_str(&std::fs::read_to_string(dir.join("state.json"))?)?;
    let raw = std::fs::read_to_string(dir.join("raw.txt"))?;
    let mut s = repo_session(&state.task, Path::new(&state.repo))?;
    // the run starts every presentation with the plan marker itself
    let c = comment(s.language.as_deref());
    let body = raw.strip_prefix(&format!("{c} plan:")).unwrap_or(&raw).to_string();
    s.replay = Some(body);
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_target_picks_the_largest_model_that_keeps_up() {
        let c = |name: &str, total, dense, active| Candidate { name: name.into(), path: String::new(), total_gib: total,
            dense_gib: dense, active_expert_gib: active };
        let cands = [c("30B", 17.3, 1.3, 1.0), c("235B", 132.4, 4.5, 7.99), c("480B", 270.1, 6.8, 13.17)];
        let laptop = Machine { ram_gib: 32.0, ssd_gibps: 6.0, ram_gibps: 50.0 };
        let pick = |t| choose_for_rate(&cands, &laptop, t, 6.0).0.map(|b| b.name);
        // the 235B estimate (~1.28 tok/s) matches the measured 1.24-1.27 on the laptop stand-in
        let tps = estimate_tps(&cands[1], &laptop, 6.0);
        assert!((1.15..1.4).contains(&tps), "{tps}");
        assert_eq!(pick(2.9).as_deref(), Some("30B"));
        assert_eq!(pick(1.0).as_deref(), Some("235B"));
        assert_eq!(pick(0.5).as_deref(), Some("480B"));
    }

    fn qwen(name: &str, total: f64, active: f64) -> Candidate {
        Candidate { name: name.into(), path: String::new(), total_gib: total, dense_gib: 4.5, active_expert_gib: active }
    }

    #[test]
    fn estimate_matches_the_measured_laptop_run() {
        // Qwen3-235B Q4 on the 32 GB stand-in measured 0.6-0.78 tok/s on a 3.3 GiB/s SSD
        let m = Machine { ram_gib: 32.0, ssd_gibps: 3.3, ram_gibps: 50.0 };
        let tps = estimate_tps(&qwen("235b", 132.4, 7.8), &m, 6.0);
        assert!(tps > 0.5 && tps < 1.0, "{tps}");
    }

    #[test]
    fn opens_the_file_the_task_names() {
        let dir = std::env::temp_dir().join(format!("ducky_on2_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("weather")).unwrap();
        std::fs::write(dir.join("weather/__init__.py"), "x = 1\n").unwrap();
        std::fs::write(dir.join("weather/client.py"), "def fetch():\n    return 1\n\n\n\n").unwrap();
        std::fs::write(dir.join("weather/api.py"), "def get(): pass\n").unwrap();
        let s = repo_session("use it in weather/api.py", &dir).unwrap();
        assert_eq!(s.path.as_deref(), Some("weather/api.py"));
        let s = repo_session("speed it up", &dir).unwrap();
        assert_eq!(s.path.as_deref(), Some("weather/client.py"));   // the largest source file
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn opens_a_source_file_not_a_test() {
        let dir = std::env::temp_dir().join(format!("ducky_on_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tests")).unwrap();
        std::fs::create_dir_all(dir.join("weather")).unwrap();
        std::fs::write(dir.join("tests/test_api.py"), "def test_x(): pass\n").unwrap();
        std::fs::write(dir.join("weather/api.py"), "def get(): pass\n").unwrap();
        let s = repo_session("task", &dir).unwrap();
        assert_eq!(s.path.as_deref(), Some("weather/api.py"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn picks_the_largest_model_that_fits_the_budget() {
        let m = Machine { ram_gib: 32.0, ssd_gibps: 5.0, ram_gibps: 50.0 };
        let cands = [qwen("30b", 17.3, 1.2), qwen("235b", 132.4, 7.8), qwen("480b", 270.1, 13.2)];
        let (best, _) = choose(&cands, &m, Duration::from_secs(9 * 3600), 4000, 6.0);
        assert_eq!(best.unwrap().name, "480b");                  // a night is plenty for 4000 tokens
        let (best, _) = choose(&cands, &m, Duration::from_secs(600), 4000, 6.0);
        assert_eq!(best.unwrap().name, "30b");                   // ten minutes is not
    }
}
