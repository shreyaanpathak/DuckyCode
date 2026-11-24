mod config;
mod inference;
mod narrator;
mod overnight;
mod pacer;
mod server;
mod speech;
mod tts;
mod verify;

use anyhow::{Context, Result};
use base64::Engine;
use inference::{comment, file_messages, messages, Session};
use pacer::Progress;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{error, info};
use vscode_bridge::{ExtensionMessage, OrchestratorMessage as Msg, RequestMode};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "duckycode=info,orchestrator=info".into()))
        .with_writer(std::io::stderr)
        .init();

    // `duckycode overnight ...`: a time-budgeted unattended run (see overnight.rs); otherwise the editor protocol
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("overnight") {
        return overnight::main(&args[2..]).await;
    }
    if args.get(1).map(String::as_str) == Some("pick") {
        return overnight::pick_main(&args[2..]);
    }

    let cfg = config::Config::from_env();
    info!("llama-server: {}", cfg.server_url);

    let (out_tx, mut out_rx) = mpsc::channel::<Msg>(256);
    tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            match serde_json::to_string(&msg) {
                Ok(json) => println!("{json}"),
                Err(e) => error!("serialize: {e}"),
            }
        }
    });
    let status = |state: &str, text: String| Msg::Status { state: state.into(), text, progress: None };

    let _server = match cfg.llama_server_bin {
        Some(ref bin) => Some(server::spawn(bin, &cfg).await?),
        None => None,
    };
    // Tell the editor what is happening while the model server comes up (it can take minutes).
    let host = cfg.server_url.split("://").nth(1).unwrap_or(&cfg.server_url).split(':').next().unwrap_or("").to_string();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20 * 60);
    let mut last = String::new();
    loop {
        let (state, text, progress) = match inference::health(&cfg.server_url).await {
            inference::Health::Ready => break,
            inference::Health::Loading => match model_load_percent() {
                Some(p) if p < 100 => ("loading", format!("Loading the model on {host}: {p}%"), Some(p as f64 / 100.0)),
                _ => ("loading", format!("Loading the model on {host}…"), None),
            },
            inference::Health::Down => match weights_read_percent() {
                Some(p) if p < 100 => ("starting", format!("Reading the model weights into memory on {host}: {p}%"), Some(p as f64 / 100.0)),
                _ => ("starting", format!("Starting the model server on {host}…"), None),
            },
        };
        if text != last {
            info!("{text}");
            let _ = out_tx.send(Msg::Status { state: state.into(), text: text.clone(), progress }).await;
            last = text;
        }
        anyhow::ensure!(std::time::Instant::now() < deadline, "llama-server at {} did not come up within 20 minutes", cfg.server_url);
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
    }
    info!("llama-server healthy, warming up");
    let _ = out_tx.send(status("warming", "Warming up the model (slow only the first time)…".into())).await;
    let t0 = std::time::Instant::now();
    match inference::prefill(&cfg.server_url, file_messages(&Session::default())).await {
        Ok(()) => info!("warm-up done in {:.1}s", t0.elapsed().as_secs_f64()),
        Err(e) => error!("warm-up failed (continuing): {e}"),
    }
    let _ = out_tx.send(status("ready", format!("Ready (model on {host})"))).await;

    let tts = tts::Tts::from_env();

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut session: Option<Session> = None;
    let mut progress: Option<Arc<Progress>> = None;
    let mut gen: Option<JoinHandle<()>> = None;
    // The latest prefill (file, pre-baked request, or interjection prefix). A run waits for it, so both use
    // the same cached slot instead of racing.
    let mut priming: Option<JoinHandle<()>> = None;
    // A pre-baked request and its pre-generated opening sentence: (prompt key, plan line).
    let prebaked: Arc<std::sync::Mutex<Option<(String, String)>>> = Arc::default();
    let ctx = RunCtx {
        out: out_tx.clone(),
        tts: tts.clone(),
        cfg: cfg.clone(),
        manual: Arc::new(AtomicBool::new(false)),
        checkins: Arc::new(pacer::CheckIns::default()),
    };

    while let Some(line) = lines.next_line().await? {
        let msg = match serde_json::from_str::<ExtensionMessage>(&line) {
            Ok(m) => m,
            Err(e) => {
                error!("bad message ({e}): {line:?}");
                continue;
            }
        };
        let mut prime = |label: &'static str, msgs: serde_json::Value| {
            if let Some(p) = priming.take() {
                p.abort(); // only the newest state matters
            }
            let (url, out) = (cfg.server_url.clone(), out_tx.clone());
            priming = Some(tokio::spawn(async move {
                let doing = if label == "file" { "Pre-reading the file…" } else { "Catching up on what you said…" };
                let _ = out.send(Msg::Status { state: "prefilling".into(), text: doing.into(), progress: None }).await;
                let t0 = std::time::Instant::now();
                let what = if label == "file" { "Reading the code" } else { "Listening" };
                match inference::prefill_with_progress(&url, msgs, Some(&out), what).await {
                    Ok(()) => info!("prefilled {label} in {:.1}s", t0.elapsed().as_secs_f64()),
                    Err(e) => error!("prefill of {label} failed: {e}"),
                }
                let _ = out.send(Msg::Status { state: "ready".into(), text: "Ready".into(), progress: None }).await;
            }));
        };
        match msg {
            ExtensionMessage::Replay { dir } => match overnight::load_replay(std::path::Path::new(&dir)) {
                Ok(s) => {
                    session = Some(s.clone());
                    progress = Some(start(&mut gen, async { None }, s, None, &ctx));
                }
                Err(e) => {
                    let _ = out_tx.send(Msg::Error { message: format!("cannot load the overnight run in {dir}: {e:#}") }).await;
                }
            },
            ExtensionMessage::Ping => {
                let _ = out_tx.send(Msg::Pong).await;
            }
            ExtensionMessage::Spoken { id } => tts.ack(id),
            ExtensionMessage::Prime { context, language, request, cursor, path, files } => match request {
                Some(request) => {
                    // Pre-bake the whole request and generate its opening sentence, so Start speaks instantly.
                    let s = Session { request, context, language, cursor, path, files, ..Default::default() };
                    let key = session_key(&s);
                    if prebaked.lock().unwrap().as_ref().is_some_and(|(k, _)| *k == key) {
                        continue;
                    }
                    if let Some(p) = priming.take() {
                        p.abort();
                    }
                    let (url, store, out) = (cfg.server_url.clone(), prebaked.clone(), out_tx.clone());
                    let plan = format!("{} plan:", comment(s.language.as_deref()));
                    let (msgs, prefill) = (messages(&s, &plan), inference::assistant_prefill(&s, &plan));
                    priming = Some(tokio::spawn(async move {
                        let _ = out.send(Msg::Status { state: "prefilling".into(), text: "Preparing the opening…".into(), progress: None }).await;
                        let t0 = std::time::Instant::now();
                        // A pre-baked demo is saved to disk the first time and restored on later server starts.
                        let saved = SavedPrompt::new(&url, &msgs).await;
                        if let Some(line) = saved.as_ref().and_then(|s| s.opening()) {
                            match inference::slot_file(&url, "restore", &saved.as_ref().unwrap().bin).await {
                                Ok(()) => {
                                    info!("restored the pre-baked demo from disk in {:.1}s", t0.elapsed().as_secs_f64());
                                    *store.lock().unwrap() = Some((key.clone(), line));
                                }
                                Err(e) => error!("{e}; pre-baking it again"),
                            }
                        }
                        if store.lock().unwrap().is_none() {
                            match inference::complete_line_with_progress(&url, msgs, &prefill, Some(&out)).await {
                                Ok(line) if !line.trim().is_empty() => {
                                    info!("pre-baked request and opening in {:.1}s: {}", t0.elapsed().as_secs_f64(), line.trim());
                                    if let Some(s) = &saved {
                                        s.save(&url, &line).await;
                                    }
                                    *store.lock().unwrap() = Some((key, line));
                                }
                                Ok(_) => error!("pre-baked opening came back empty"),
                                Err(e) => error!("pre-baking failed: {e}"),
                            }
                        }
                        let _ = out.send(Msg::Status { state: "ready".into(), text: "Ready".into(), progress: None }).await;
                    }));
                }
                None => prime("file", file_messages(&Session { context, language, path, files, ..Default::default() })),
            },
            ExtensionMessage::SetMode { manual } => ctx.manual.store(manual, Ordering::Relaxed),
            ExtensionMessage::Continue { id } => ctx.checkins.resume(id),
            ExtensionMessage::Clear => {
                // Forget the conversation; the next request starts from scratch (the code is not touched).
                if let Some(h) = gen.take() {
                    h.abort();
                }
                session = None;
                progress = None;
            }
            ExtensionMessage::Request { text, context, language, cursor, mode, manual, path, files } => {
                ctx.manual.store(manual, Ordering::Relaxed);
                let explain = mode == RequestMode::Explain;
                let s = Session { request: text, context, language, cursor, kept: String::new(), explain, path, files, replay: None };
                session = Some(s.clone());
                // Wait for any pre-baking in flight, then use its opening if this is the same request.
                let p = priming.take();
                let (key, store) = (session_key(&s), prebaked.clone());
                let opening = async move {
                    if let Some(p) = p {
                        let _ = p.await;
                    }
                    let mut g = store.lock().unwrap();
                    match g.take() {
                        Some((k, line)) if k == key => Some(line),
                        other => { *g = other; None }
                    }
                };
                progress = Some(start(&mut gen, opening, s, None, &ctx));
            }
            ExtensionMessage::Interrupt { applied } => {
                // Aborting drops the HTTP stream (llama-server stops) and any wait on speech.
                if let Some(h) = gen.take() {
                    h.abort();
                }
                if let (Some(s), Some(p)) = (session.as_mut(), progress.as_ref()) {
                    tracing::debug!("interrupted run's raw stream:\n{}", p.raw_text());
                    s.kept = p.cut(applied);
                    tracing::debug!("interrupt after {applied} tokens; continuing from:\n{}", s.kept);
                    // Speculative prefill: everything up to the user's words is known now, so prefill it while
                    // they are still speaking; the redirect then only prefills their words.
                    let user = format!("{} user:", comment(s.language.as_deref()));
                    prime("interjection prefix", messages(s, &user));
                }
            }
            ExtensionMessage::Redirect { text } => match session.clone() {
                Some(s) => {
                    let p = priming.take();
                    let ready = async move {
                        if let Some(p) = p {
                            let _ = p.await;
                        }
                        None
                    };
                    progress = Some(start(&mut gen, ready, s, Some(text), &ctx));
                }
                None => {
                    let _ = out_tx.send(Msg::Error { message: "nothing to redirect yet".into() }).await;
                }
            },
            ExtensionMessage::Interject { audio_wav_b64 } => {
                let (out, url) = (out_tx.clone(), cfg.stt_url.clone());
                tokio::spawn(async move {
                    let msg = match transcribe(url, &audio_wav_b64).await {
                        Ok(text) => Msg::Transcript { text },
                        Err(e) => Msg::Error { message: format!("speech-to-text: {e:#}") },
                    };
                    let _ = out.send(msg).await;
                });
            }
        }
    }
    Ok(())
}

/// Start a run once `ready` resolves (it waits for any prefill in flight and yields a pre-baked opening).
/// What every run shares: where to send messages, the voice, settings, and the step-mode state.
#[derive(Clone)]
struct RunCtx {
    out: mpsc::Sender<Msg>,
    tts: tts::Tts,
    cfg: config::Config,
    manual: Arc<AtomicBool>,
    checkins: Arc<pacer::CheckIns>,
}

fn start(
    gen: &mut Option<JoinHandle<()>>,
    ready: impl std::future::Future<Output = Option<String>> + Send + 'static,
    session: Session,
    interjection: Option<String>,
    ctx: &RunCtx,
) -> Arc<Progress> {
    if let Some(h) = gen.take() {
        h.abort();
    }
    let progress = Arc::new(Progress::default());
    let (p, c) = (progress.clone(), ctx.clone());
    *gen = Some(tokio::spawn(async move {
        let opening = ready.await;
        pacer::run(session, interjection, opening, p, c.out, c.tts, c.cfg, c.manual, c.checkins).await
    }));
    progress
}

/// How much of the model the server job has read into memory, from ~/.duckycode/load_progress ("<job> <percent>"),
/// if that file belongs to the job this orchestrator runs in.
fn weights_read_percent() -> Option<u32> {
    let line = config::shared_file("load_progress")?;
    let (job, pct) = line.split_once(' ')?;
    let ours = std::env::var("SLURM_JOB_ID").map(|j| j == job).unwrap_or(true);
    if ours { pct.trim().parse().ok() } else { None }
}

/// llama-server's own loading progress: llama.cpp prints a dot each time loading passes another percent, so
/// the run of dots at the end of a line in the server's log (~/.duckycode/server_log says where) is about the
/// percentage done. Only used when the log belongs to the job this orchestrator runs in.
fn model_load_percent() -> Option<u32> {
    use std::io::{Read, Seek, SeekFrom};
    let line = config::shared_file("server_log")?;
    let (job, path) = line.split_once(' ')?;
    if std::env::var("SLURM_JOB_ID").map(|j| j != job).unwrap_or(false) {
        return None;
    }
    let mut f = std::fs::File::open(path.trim()).ok()?;
    let len = f.metadata().ok()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(64 * 1024))).ok()?;
    let mut tail = Vec::new();
    f.read_to_end(&mut tail).ok()?;
    let text = String::from_utf8_lossy(&tail);
    // The dots continue whatever line was printed last; ordinary log lines end in at most "...".
    let dots = text.lines().rev().find_map(|l| {
        let n = l.trim_end().len() - l.trim_end().trim_end_matches('.').len();
        (n >= 4).then_some(n)
    })?;
    Some(dots.min(100) as u32)
}

/// A pre-baked prompt saved on disk: the server's prompt cache (`bin`, in its --slot-save-path folder) plus the
/// opening sentence that was generated for it (a small JSON file next to it). The name is a fingerprint of the
/// model and the exact prompt, so any change to either simply means it gets pre-baked (and saved) again.
struct SavedPrompt {
    bin: String,
    sidecar: std::path::PathBuf,
}

impl SavedPrompt {
    async fn new(url: &str, msgs: &serde_json::Value) -> Option<Self> {
        use std::hash::{Hash, Hasher};
        let dir = config::shared_file("slot_dir")?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        inference::model_id(url).await.hash(&mut h);
        msgs.to_string().hash(&mut h);
        let name = format!("demo-{:016x}", h.finish());
        Some(SavedPrompt { bin: format!("{name}.bin"), sidecar: std::path::Path::new(&dir).join(format!("{name}.json")) })
    }

    /// The saved opening sentence, if this prompt has been saved before.
    fn opening(&self) -> Option<String> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&self.sidecar).ok()?).ok()?;
        v["opening"].as_str().map(String::from)
    }

    async fn save(&self, url: &str, opening: &str) {
        match inference::slot_file(url, "save", &self.bin).await {
            Ok(()) => {
                let json = serde_json::json!({ "opening": opening }).to_string();
                if let Err(e) = std::fs::write(&self.sidecar, json) {
                    error!("could not save the pre-baked opening: {e}");
                } else {
                    info!("saved the pre-baked demo to disk ({})", self.bin);
                }
            }
            Err(e) => error!("could not save the pre-baked demo: {e}"),
        }
    }
}

/// Identity of a request's prompt, to match a pre-baked request.
fn session_key(s: &Session) -> String {
    serde_json::to_string(&(&s.request, &s.context, &s.language, &s.cursor, &s.path, &s.files)).unwrap_or_default()
}

async fn transcribe(url: Option<String>, audio_wav_b64: &str) -> Result<String> {
    let url = url.context("no speech server is running on the model's node (it starts with the server job)")?;
    let wav = base64::engine::general_purpose::STANDARD.decode(audio_wav_b64)?;
    let text = inference::transcribe(&url, wav).await?;
    // Whisper answers silence with punctuation ". . . ."; that means nothing was heard.
    Ok(if text.chars().any(char::is_alphanumeric) { text } else { String::new() })
}
