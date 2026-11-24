//! Producer/presenter pacing.
//!
//! The producer streams tokens from the model as fast as it decodes and splits them into code, speech and
//! editor operations. The presenter types code at a human pace, pauses to speak, and forwards operations.
//! Everything the producer makes while the presenter is speaking or typing lands in a buffer, so fast decode
//! stretches pay for slow ones (expert cache misses, NVMe reads) and for narration pauses.
//!
//! The presenter also records, after every token and every spoken line, how much of the raw stream the user
//! has seen. An interjection cuts the stream there and the next run continues the same stream, so the whole
//! earlier prompt stays a prompt-cache hit.

use crate::{
    config::Config,
    inference::{comment, messages, stream_chat, Session},
    narrator::{Item, Partial, Speech, Splitter},
    speech::speakable,
    tts::Tts,
};
use anyhow::Result;
use base64::Engine;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{info, warn};
use vscode_bridge::{OrchestratorMessage as Msg, SpeechKind};

/// A spoken line's audio, being synthesized in the background (base64 WAV, or None on failure).
type Audio = JoinHandle<Option<String>>;

/// Start synthesizing a line as soon as it is known, so the audio is ready by the time the presenter (which
/// lags behind generation while it types earlier code) reaches it.
fn start_synthesis(cfg: &Config, text: &str) -> Option<Audio> {
    let url = cfg.tts_url.clone()?;
    let (voice, text) = (cfg.tts_voice.clone(), text.to_string());
    Some(tokio::spawn(async move {
        match Tts::synthesize(&url, &voice, &text).await {
            Ok(wav) => Some(base64::engine::general_purpose::STANDARD.encode(wav)),
            Err(e) => {
                warn!("neural TTS failed, the editor's own voice will be used: {e}");
                None
            }
        }
    }))
}

/// A parsed item, made speakable, with its audio already on the way for spoken lines.
fn prepare(item: Item, cfg: &Config) -> (Item, Option<Audio>) {
    match item {
        Item::Speak { kind, text, raw_end } => {
            let text = speakable(&text);
            let audio = start_synthesis(cfg, &text);
            (Item::Speak { kind, text, raw_end }, audio)
        }
        other => (other, None),
    }
}

/// How much of a run the user has seen.
#[derive(Default)]
pub struct Progress {
    /// The whole raw stream: what was prefilled for this run, then everything the model generated.
    raw: Mutex<String>,
    /// (tokens sent so far, raw offset) at each point where the stream can be cut cleanly.
    cuts: Mutex<Vec<(usize, usize)>>,
}

impl Progress {
    /// The raw stream up to what the editor has applied (`applied` tokens), cut back to a line boundary.
    pub fn cut(&self, applied: usize) -> String {
        let raw = self.raw.lock().unwrap();
        let end = self.cuts.lock().unwrap().iter().rev().find(|(n, _)| *n <= applied).map(|&(_, r)| r).unwrap_or(0);
        let end = end.min(raw.len());
        let end = if end == 0 || raw.as_bytes()[end - 1] == b'\n' { end } else { raw[..end].rfind('\n').map_or(0, |i| i + 1) };
        raw[..end].to_string()
    }

    pub fn raw_text(&self) -> String {
        self.raw.lock().unwrap().clone()
    }

    fn mark(&self, tokens: usize, raw_end: usize) {
        self.cuts.lock().unwrap().push((tokens, raw_end));
    }
}

#[derive(Default)]
struct Shared {
    /// Code characters generated but not yet typed.
    buffered: AtomicUsize,
    /// Measured code characters per second coming out of the model (f64 bits, 0 = not yet known).
    gen_cps: AtomicU64,
}

impl Shared {
    fn gen_cps(&self) -> f64 {
        f64::from_bits(self.gen_cps.load(Ordering::Relaxed))
    }
}

/// Typing speed that keeps about `buffer_secs` of code buffered: faster when the buffer is full,
/// slower when it runs low, always within human-looking bounds.
fn typing_rate(buffered: usize, gen_cps: f64, cfg: &Config) -> f64 {
    let base = if gen_cps > 0.0 { gen_cps } else { cfg.typing_cps };
    let target = (base * cfg.buffer_secs).max(1.0);
    let factor = (buffered as f64 / target).clamp(0.5, 2.0);
    (base * factor).clamp(cfg.min_cps, cfg.max_cps)
}

/// Typing units with their end offsets: a run of spaces/tabs is one keystroke, everything else per character.
fn units(s: &str) -> Vec<(&str, usize)> {
    let mut out = Vec::new();
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == ' ' || c == '\t' {
            while let Some(&(_, n)) = chars.peek() {
                if n == ' ' || n == '\t' { chars.next(); } else { break; }
            }
        }
        let end = chars.peek().map(|&(j, _)| j).unwrap_or(s.len());
        out.push((&s[i..end], end));
    }
    out
}

fn speech_kind(k: Speech) -> SpeechKind {
    match k {
        Speech::Plan => SpeechKind::Plan,
        Speech::Narrate => SpeechKind::Narrate,
        Speech::Explain => SpeechKind::Explain,
    }
}

static NEXT_SPEECH: AtomicU64 = AtomicU64::new(1);

/// The user sounds lost or asks how things fit together: a picture helps more than more words.
fn wants_diagram(text: &str) -> bool {
    let t = text.to_lowercase();
    ["confus", "lost", "don't get", "dont get", "don't understand", "dont understand", "fit together", "big picture",
     "overview", "diagram", "architecture", "draw", "how does it all", "how do these", "how does this all", "visual"]
        .iter()
        .any(|k| t.contains(k))
}

/// A question rather than a request for a change ("why an ordered dict?", but not "can you use a list?").
fn is_question(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    let t = t.trim_start_matches(|c: char| !c.is_alphanumeric());
    let t = ["wait", "hmm", "so", "ok", "okay", "um", "actually", "and"].iter()
        .fold(t.to_string(), |acc, w| acc.strip_prefix(w).map(|r| r.trim_start_matches([',', ' ', '.']).to_string()).unwrap_or(acc));
    let asks_change = ["can you", "could you", "would you", "will you", "please", "make ", "use ", "change", "switch",
        "add ", "remove", "don't", "do not", "instead", "rename", "let's", "lets "].iter().any(|k| t.contains(k)) &&
        !t.starts_with("why") && !t.starts_with("how come");
    if asks_change {
        return false;
    }
    t.ends_with('?') || ["why", "what", "how", "when", "where", "which", "who", "is ", "are ", "does ", "do ", "isn't",
        "doesn't", "wouldn't", "shouldn't"].iter().any(|w| t.starts_with(w))
}

/// Said when the model is still working and nothing is ready to show, instead of going quiet.
const FILLERS: [&str; 5] = [
    "Hmm, let me think about this next part.",
    "Okay, give me a second here.",
    "Let me work out the details.",
    "Bear with me, this part is a little tricky.",
    "Alright, thinking it through.",
];

/// What to ask the engine for: the user's pace, nudged up while the typing buffer runs low and down while it is
/// full, so the engine spends no more memory and power than the person can use.
fn engine_target(base_tps: f64, buffered: usize, gen_cps: f64, cfg: &Config) -> f64 {
    let rate = if gen_cps > 0.0 { gen_cps } else { cfg.typing_cps };
    let want = (rate * cfg.buffer_secs).max(1.0);
    let fill = buffered as f64 / want;                // 1.0 = the buffer is where it should be
    base_tps * (1.0 + 0.5 * (1.0 - fill)).clamp(0.7, 1.5)
}

const CHECK_PHRASES: [&str; 4] = [
    "Does that make sense so far?",
    "Make sense?",
    "Any questions before I keep going?",
    "Does that part make sense?",
];

/// Step mode check-ins waiting for the user's go-ahead.
#[derive(Default)]
pub struct CheckIns {
    waiting: Mutex<std::collections::HashMap<u64, tokio::sync::oneshot::Sender<()>>>,
}

impl CheckIns {
    pub fn resume(&self, id: u64) {
        if let Some(tx) = self.waiting.lock().unwrap().remove(&id) {
            let _ = tx.send(());
        }
    }

    async fn wait(&self, id: u64) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.waiting.lock().unwrap().insert(id, tx);
        let _ = rx.await;
    }
}

/// Speak a line (its audio may already be synthesized) with a natural beat before and after, and wait for it.
async fn present_speech(kind: SpeechKind, text: &str, audio: Option<Audio>, out: &mpsc::Sender<Msg>, tts: &Tts, cfg: &Config) {
    tokio::time::sleep(Duration::from_millis(cfg.pause_before_ms)).await;
    let audio_wav_b64 = match audio {
        Some(h) => h.await.ok().flatten(),
        None => None,
    };
    let id = NEXT_SPEECH.fetch_add(1, Ordering::Relaxed);
    let _ = out.send(Msg::Narrate { id, kind, text: text.to_string(), speak: tts.is_client(), audio_wav_b64 }).await;
    tts.speak_id(id, text).await;
    tokio::time::sleep(Duration::from_millis(cfg.pause_after_ms)).await;
}

/// One generation run. `interjection` is what the user said after interrupting; without it this is a fresh
/// request. `opening` is a pre-generated plan sentence (already in the prompt cache): it is spoken at once
/// while the model continues after it. `manual` (step mode) can change during the run. Returns when everything
/// generated has been typed and spoken.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    mut session: Session,
    interjection: Option<String>,
    opening: Option<String>,
    progress: Arc<Progress>,
    out: mpsc::Sender<Msg>,
    tts: Tts,
    cfg: Config,
    manual: Arc<std::sync::atomic::AtomicBool>,
    checkins: Arc<CheckIns>,
) {
    let _ = out.send(Msg::Start).await;
    let c = comment(session.language.as_deref());
    let shared = Arc::new(Shared::default());
    let (item_tx, mut item_rx) = mpsc::unbounded_channel::<(Item, Option<Audio>)>();

    // Forced start of the continuation: the opening plan, or the user's words and an acknowledgement.
    // Speech comes first either way, which also covers the remaining prefill time.
    let (user_line, forced) = match (&interjection, &opening) {
        // Confusion or a big-picture question: the reply starts by drawing a diagram (left to itself, the model
        // just keeps talking). Otherwise "Okay," steers it toward doing what was asked rather than defending
        // its original choice.
        (Some(text), _) if wants_diagram(text) => (format!("{c} user: {}\n", text.replace('\n', " ")), "@@ diagram\n".to_string()),
        // A question gets an answer, not a change of plan: the model sees that note (the user does not).
        (Some(text), _) if is_question(text) => (
            format!("{c} user: {}\n{c} (a question: answer it, then carry on with the same approach and code)\n", text.replace('\n', " ")),
            format!("{c} narrate:"),
        ),
        (Some(text), _) => (format!("{c} user: {}\n", text.replace('\n', " ")), format!("{c} narrate: Okay,")),
        (None, Some(line)) => {
            session.kept = format!("{c} plan:{line}\n");
            let opening = Item::Speak { kind: Speech::Plan, text: line.trim().to_string(), raw_end: session.kept.len() };
            let _ = item_tx.send(prepare(opening, &cfg));
            (String::new(), String::new())
        }
        (None, None) if session.kept.is_empty() => (String::new(), format!("{c} plan:")),
        (None, None) => (String::new(), format!("{c} narrate:")),
    };
    let tail = format!("{user_line}{forced}");
    {
        *progress.raw.lock().unwrap() = format!("{}{tail}", session.kept);
        let shown = if opening.is_some() { 0 } else { session.kept.len() + user_line.len() };
        progress.mark(0, shown);
    }
    let mut splitter = Splitter::new(session.kept.len());
    let _ = splitter.push(&tail); // the forced partial line stays held; complete prefix lines were already shown
    let producer = produce(&session, &tail, splitter, item_tx, shared.clone(), progress.clone(), out.clone(), &cfg);

    let explain = session.explain;
    // Tell the engine how fast this user needs output, every couple of seconds while this run lasts.
    let target_writer = cfg.engine_target_file.clone().map(|path| {
        let (shared, cfg2) = (shared.clone(), cfg.clone());
        tokio::spawn(async move {
            loop {
                let t = engine_target(cfg2.target_tps, shared.buffered.load(Ordering::Relaxed), shared.gen_cps(), &cfg2);
                let _ = std::fs::write(&path, format!("{t:.2}\n"));
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        })
    });
    let presenter = async {
        let (mut sent, mut in_replace) = (0usize, false);
        // Step mode: something new has been shown since the last "does that make sense?".
        let (mut since_check, mut n_checks) = (false, 0usize);
        let mut last_check = std::time::Instant::now();
        let (mut n_fillers, mut last_filler) = (0usize, std::time::Instant::now());
        // What the user sees: time spent with nothing ready to show (the model is behind), before and after the
        // first output, over the whole presentation.
        let (t_present, mut waiting, mut first_wait, mut got_first) = (Instant::now(), 0.0f64, 0.0f64, false);
        loop {
            // Nothing new for a while but the model is still working: say a filler rather than go quiet.
            let w0 = Instant::now();
            let next = if cfg.filler_secs > 0.0 {
                match tokio::time::timeout(Duration::from_secs_f64(cfg.filler_secs), item_rx.recv()).await {
                    Ok(next) => {
                        let w = w0.elapsed().as_secs_f64();
                        if got_first { waiting += w } else { first_wait += w }
                        next
                    }
                    Err(_) => {
                        let w = w0.elapsed().as_secs_f64();
                        if got_first { waiting += w } else { first_wait += w }
                        if !in_replace && last_filler.elapsed() >= Duration::from_secs(12) {
                            let phrase = FILLERS[n_fillers % FILLERS.len()];
                            n_fillers += 1;
                            present_speech(SpeechKind::Ack, phrase, start_synthesis(&cfg, phrase), &out, &tts, &cfg).await;
                            last_filler = std::time::Instant::now();
                        }
                        continue;
                    }
                }
            } else {
                let next = item_rx.recv().await;
                let w = w0.elapsed().as_secs_f64();
                if got_first { waiting += w } else { first_wait += w }
                next
            };
            let Some((item, audio)) = next else { break };
            got_first = true;
            // At the start of each new part (the next narrated block, or the next part being explained), step
            // mode asks whether the last one made sense and waits. Generation carries on meanwhile; a question or
            // change interrupts this run like any interjection.
            let boundary = match &item {
                Item::Show { .. } => explain,
                Item::Speak { kind, .. } => !explain && *kind != Speech::Plan,
                _ => false,
            };
            let spaced = last_check.elapsed() >= Duration::from_secs(cfg.checkin_gap_secs);
            if boundary && since_check && spaced && !in_replace && manual.load(Ordering::Relaxed) {
                let phrase = CHECK_PHRASES[n_checks % CHECK_PHRASES.len()];
                n_checks += 1;
                present_speech(SpeechKind::Ack, phrase, start_synthesis(&cfg, phrase), &out, &tts, &cfg).await;
                let id = NEXT_SPEECH.fetch_add(1, Ordering::Relaxed);
                let _ = out.send(Msg::CheckIn { id }).await;
                checkins.wait(id).await;
                since_check = false;
                last_check = std::time::Instant::now();
            }
            match item {
                Item::Speak { kind, text, raw_end } => {
                    present_speech(speech_kind(kind), &text, audio, &out, &tts, &cfg).await;
                    if !in_replace {
                        progress.mark(sent, raw_end);
                    }
                }
                Item::Show { target, raw_end } => {
                    if explain {
                        let _ = out.send(Msg::Show { target }).await;
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        since_check = true;
                        progress.mark(sent, raw_end);
                    }
                }
                Item::Open { path, raw_end } => {
                    let _ = out.send(Msg::Open { path }).await;
                    tokio::time::sleep(Duration::from_millis(600)).await; // the file comes into view
                    if !in_replace {
                        progress.mark(sent, raw_end);
                    }
                }
                Item::Diagram { source, raw_end } => {
                    let _ = out.send(Msg::Diagram { source }).await;
                    tokio::time::sleep(Duration::from_millis(800)).await; // a moment to look at it
                    since_check = true;
                    if !in_replace {
                        progress.mark(sent, raw_end);
                    }
                }
                // Explain mode never edits: editing operations and code are dropped.
                Item::Insert { .. } | Item::Replace { .. } | Item::EndReplace { .. } if explain => {}
                Item::Code { text, .. } if explain => {
                    shared.buffered.fetch_sub(text.chars().count(), Ordering::Relaxed);
                }
                Item::Insert { at } => {
                    let _ = out.send(Msg::Insert { at }).await;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                Item::Replace { search } => {
                    in_replace = true;
                    let _ = out.send(Msg::Replace { search }).await;
                    tokio::time::sleep(Duration::from_millis(700)).await; // let the old lines be seen
                }
                Item::EndReplace { raw_end } => {
                    in_replace = false;
                    let _ = out.send(Msg::EndReplace).await;
                    progress.mark(sent, raw_end);
                }
                Item::Code { text, raw_start } => {
                    since_check = true;
                    for (unit, end) in units(&text) {
                        let _ = out.send(Msg::Token { text: unit.to_string() }).await;
                        sent += 1;
                        if !in_replace {
                            progress.mark(sent, raw_start + end);
                        }
                        shared.buffered.fetch_sub(unit.chars().count(), Ordering::Relaxed);
                        let cps = typing_rate(shared.buffered.load(Ordering::Relaxed), shared.gen_cps(), &cfg);
                        tokio::time::sleep(Duration::from_secs_f64(1.0 / cps)).await;
                    }
                }
            }
        }
        info!("presentation: {:.1} s; waiting for the model {:.1} s ({:.1} s before the first output, {:.1} s after)",
            t_present.elapsed().as_secs_f64(), first_wait + waiting, first_wait, waiting);
    };

    let (result, ()) = tokio::join!(producer, presenter);
    if let Some(w) = target_writer {
        w.abort();
    }
    if let Err(e) = result {
        let _ = out.send(Msg::Error { message: e.to_string() }).await;
    }
    tracing::debug!("run finished; raw stream:\n{}", progress.raw_text());
    let _ = out.send(Msg::Done).await;
}

#[allow(clippy::too_many_arguments)]
async fn produce(
    session: &Session,
    tail: &str,
    mut splitter: Splitter,
    item_tx: mpsc::UnboundedSender<(Item, Option<Audio>)>,
    shared: Arc<Shared>,
    progress: Arc<Progress>,
    out: mpsc::Sender<Msg>,
    cfg: &Config,
) -> Result<()> {
    let client = crate::inference::client()?;
    let mut first: Option<Instant> = None;
    let (mut n_tokens, mut code_chars) = (0usize, 0usize);
    let emit = |items: Vec<Item>, code_chars: &mut usize| {
        for item in items {
            if let Item::Code { text, .. } = &item {
                let n = text.chars().count();
                *code_chars += n;
                shared.buffered.fetch_add(n, Ordering::Relaxed);
            }
            let _ = item_tx.send(prepare(item, cfg));
        }
    };
    // Replay of earlier output (overnight mode): the same parsing and presentation, without the model.
    if let Some(text) = session.replay.as_deref() {
        let chunks: Vec<char> = text.chars().collect();
        for piece in chunks.chunks(16) {
            let piece: String = piece.iter().collect();
            progress.raw.lock().unwrap().push_str(&piece);
            emit(splitter.push(&piece), &mut code_chars);
            tokio::task::yield_now().await;
        }
        emit(splitter.finish(), &mut code_chars);
        return Ok(());
    }
    // Big/small split: the two models take turns on one stream (see Config::small_url).
    if let (Some(small), false) = (cfg.small_url.as_deref(), session.explain) {
        let mut tail = tail.to_string();
        let (mut by_big, mut by_small, mut handovers, mut idle_rounds) = (0usize, 0usize, 0usize, 0usize);
        let mut stats = VerifyStats::default();
        let mut small_turn = false;
        for _round in 0..400 {
            let url = if small_turn { small } else { cfg.server_url.as_str() };
            // With verification, the small model's code is held (parsed by a copy of the splitter) until checked.
            let hold = small_turn && cfg.verify_threshold.is_some();
            let mut probe = hold.then(|| splitter.clone());
            let started_in_replace = splitter.in_replace();
            let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<String>();
            let stream = stream_chat(&client, url, messages(session, &tail), cfg.max_tokens, tok_tx, out.clone());
            let (mut text, mut n, mut handover, mut chunked) = (String::new(), 0usize, false, false);
            let consume = async {
                while let Some(tok) = tok_rx.recv().await {
                    let t0 = *first.get_or_insert_with(Instant::now);
                    n += 1;
                    n_tokens += 1;
                    text.push_str(&tok);
                    let sp = match probe.as_mut() {
                        Some(p) => {
                            p.push(&tok);
                            p
                        }
                        None => {
                            progress.raw.lock().unwrap().push_str(&tok);
                            emit(splitter.push(&tok), &mut code_chars);
                            &mut splitter
                        }
                    };
                    let secs = t0.elapsed().as_secs_f64();
                    if secs > 1.0 {
                        shared.gen_cps.store((code_chars as f64 / secs).to_bits(), Ordering::Relaxed);
                    }
                    // The new lines of a replace block are code, so the small model writes them too; other blocks
                    // (the search part, diagrams) are never split between the models.
                    if !small_turn && sp.in_replace() && sp.partial() == Some(Partial::Code) {
                        handover = true;
                        break;
                    }
                    if sp.in_block() {
                        continue;
                    }
                    match (small_turn, sp.partial()) {
                        (false, Some(Partial::Code)) => { handover = true; break; }   // the big model starts code
                        (true, Some(Partial::Speech)) | (true, Some(Partial::Op)) => {
                            // the small model wants to talk or restructure: that is the big model's part
                            let dropped = sp.discard_partial();
                            if !hold {
                                let mut raw = progress.raw.lock().unwrap();
                                let keep = raw.len() - dropped;
                                raw.truncate(keep);
                            }
                            let keep = text.len() - dropped;
                            text.truncate(keep);
                            handover = true;
                            break;
                        }
                        _ => {}
                    }
                    if hold && text.ends_with('\n') && text.lines().count() >= cfg.verify_lines {
                        chunked = true;   // check what is there now, then let the small model go on
                        break;
                    }
                }
                drop(tok_rx);   // stops the stream: the server notices the closed connection
            };
            let (res, ()) = tokio::join!(stream, consume);
            if let Err(e) = res {
                if !handover && !chunked {
                    return Err(e);
                }
            }
            if hold && !text.trim().is_empty() {
                text = verify_segment(&client, cfg, session, &tail, &text, started_in_replace, &mut stats).await;
                progress.raw.lock().unwrap().push_str(&text);
                emit(splitter.push(&text), &mut code_chars);
            }
            if small_turn { by_small += n } else { by_big += n }
            tail.push_str(&text);
            idle_rounds = if n == 0 { idle_rounds + 1 } else { 0 };
            if handover {
                handovers += 1;
                small_turn = !small_turn;
            } else if chunked {
                // the small model goes on after its checked lines
            } else if small_turn {
                small_turn = false;   // the small model ended (closed the code): the big model decides what is next
            } else {
                break;                // the big model ended: done
            }
            if idle_rounds >= 2 {
                break;
            }
        }
        emit(splitter.finish(), &mut code_chars);
        if let Some(t0) = first {
            info!("split: {n_tokens} tokens in {:.1} s ({by_big} by the big model, {by_small} by the small one, {handovers} handovers)",
                t0.elapsed().as_secs_f64());
        }
        if stats.checked > 0 {
            info!("verify: {} segments checked in {:.1} s, {} accepted, {} fixed ({} fixes), {} unchanged after a no",
                stats.checked, stats.secs, stats.accepted, stats.fixed, stats.fixes, stats.rejected_unfixed);
        }
        return Ok(());
    }
    // Usually one round. In a repository, the model sometimes closes the code block after finishing one file even
    // though the request names another it has not touched yet: then it continues there (at most twice).
    let mut tail = tail.to_string();
    let mut rounds = 0;
    loop {
        rounds += 1;
        let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<String>();
        let stream = stream_chat(&client, &cfg.server_url, messages(session, &tail), cfg.max_tokens, tok_tx, out.clone());
        let (mut round_text, mut round_tokens) = (String::new(), 0usize);
        let split = async {
            while let Some(tok) = tok_rx.recv().await {
                let t0 = *first.get_or_insert_with(Instant::now);
                n_tokens += 1;
                round_tokens += 1;
                round_text.push_str(&tok);
                progress.raw.lock().unwrap().push_str(&tok);
                emit(splitter.push(&tok), &mut code_chars);
                let secs = t0.elapsed().as_secs_f64();
                if secs > 1.0 {
                    shared.gen_cps.store((code_chars as f64 / secs).to_bits(), Ordering::Relaxed);
                    if n_tokens % 16 == 0 {
                        let _ = out.send(Msg::Stats { model_tps: n_tokens as f64 / secs }).await;
                    }
                }
            }
        };
        let (result, ()) = tokio::join!(stream, split);
        result?;
        let written = format!("{}{tail}{round_text}", session.kept);
        let next = if rounds < 3 && !session.explain && round_tokens > 0 && round_tokens < cfg.max_tokens as usize {
            unvisited_file(session, &written)
        } else {
            None
        };
        let Some(path) = next else { break };
        let c = comment(session.language.as_deref());
        let forced = format!("{}{c} narrate: Now over to {path}.\n@@ open {path}\n", if written.ends_with('\n') { "" } else { "\n" });
        info!("the model stopped before touching {path}; continuing there");
        progress.raw.lock().unwrap().push_str(&forced);
        emit(splitter.push(&forced), &mut code_chars);
        tail = format!("{tail}{round_text}{forced}");
    }
    emit(splitter.finish(), &mut code_chars);
    if let Some(t0) = first {
        info!("generated {n_tokens} tokens at {:.2} tok/s", n_tokens as f64 / t0.elapsed().as_secs_f64());
    }
    tracing::debug!("raw output so far:\n{}", progress.raw.lock().unwrap());
    Ok(())
}

/// A repository file the request names that the output has not worked in yet (so the work is not finished).
pub(crate) fn unvisited_file(session: &Session, written: &str) -> Option<String> {
    let opened: Vec<&str> = written.lines().filter_map(|l| l.trim().strip_prefix("@@ open ")).map(str::trim).collect();
    if opened.is_empty() {
        return None; // never switched files: single-file work, done when the model says so
    }
    // The starting file counts as worked in if code was written there before the first switch.
    let before_first = written.split("@@ open ").next().unwrap_or("");
    let started_here = before_first.lines().any(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with("@@") && !t.starts_with('#') && !t.starts_with("//")
    });
    let mut paths: Vec<&str> = session.files.iter().map(|f| f.path.as_str()).collect();
    if let Some(p) = session.path.as_deref() {
        paths.push(p);
    }
    paths.into_iter()
        .filter(|p| session.request.contains(p))
        .find(|p| !opened.contains(p) && !(Some(*p) == session.path.as_deref() && started_here))
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfinished_repo_work_continues_in_the_named_file() {
        let s = Session {
            request: "Add weather/cache.py and use it in weather/api.py.".into(),
            path: Some("weather/api.py".into()),
            files: vec![vscode_bridge::RepoFile { path: "weather/cache.py".into(), text: String::new() },
                        vscode_bridge::RepoFile { path: "weather/client.py".into(), text: String::new() }],
            ..Default::default()
        };
        let only_cache = "# plan: x\n@@ open weather/cache.py\nclass C:\n    pass\n";
        assert_eq!(unvisited_file(&s, only_cache).as_deref(), Some("weather/api.py"));
        let both = format!("{only_cache}@@ open weather/api.py\nx = 1\n");
        assert_eq!(unvisited_file(&s, &both), None);
        assert_eq!(unvisited_file(&s, "x = 1\n"), None); // single file work
    }

    #[test]
    fn whitespace_runs_are_single_units_with_end_offsets() {
        let u = units("    if x:\n");
        assert_eq!(u.iter().map(|(s, _)| *s).collect::<Vec<_>>(), vec!["    ", "i", "f", " ", "x", ":", "\n"]);
        assert_eq!(u[0].1, 4);
        assert_eq!(u.last().unwrap().1, 10);
    }

    #[test]
    fn engine_target_follows_the_buffer() {
        let cfg = Config::from_env();
        let want = (cfg.typing_cps * cfg.buffer_secs) as usize;
        let low = engine_target(2.9, 0, 0.0, &cfg);
        let ok = engine_target(2.9, want, 0.0, &cfg);
        let full = engine_target(2.9, want * 4, 0.0, &cfg);
        assert!(low > ok && ok > full);
        assert!((ok - 2.9).abs() < 1e-9 && low <= 2.9 * 1.5 && full >= 2.9 * 0.7);
    }

    #[test]
    fn rate_tracks_buffer_within_bounds() {
        let cfg = Config::from_env();
        let slow = typing_rate(0, 10.0, &cfg);
        let steady = typing_rate(30, 10.0, &cfg);
        let full = typing_rate(1000, 10.0, &cfg);
        assert!(slow < steady && steady < full);
        assert!(slow >= cfg.min_cps && full <= cfg.max_cps);
    }

    #[test]
    fn confusion_asks_for_a_diagram_but_requests_do_not() {
        assert!(wants_diagram("I'm confused, how do these pieces fit together?"));
        assert!(wants_diagram("can you show me the big picture"));
        assert!(!wants_diagram("use a defaultdict instead"));
        assert!(!wants_diagram("why an OrderedDict?"));
        assert!(is_question("Wait, why are you using an OrderedDict instead of a normal dict?"));
        assert!(is_question("How would I test this?"));
        assert!(is_question("What happens if two cities are requested at the same time?"));
        assert!(!is_question("Actually, make the capacity default to 128."));
        assert!(!is_question("Can you use a deque instead?"));
        assert!(!is_question("No, don't use OrderedDict, write it with a dict and a doubly linked list."));
    }

    #[test]
    fn cut_backs_off_to_the_last_complete_line() {
        let p = Progress::default();
        *p.raw.lock().unwrap() = "# plan: x\nab\ncd".into();
        p.mark(0, 10); // after the plan line
        p.mark(1, 11); // "a"
        p.mark(2, 12); // "b"
        p.mark(3, 13); // "\n"
        p.mark(4, 14); // "c"
        assert_eq!(p.cut(0), "# plan: x\n");
        assert_eq!(p.cut(2), "# plan: x\n");
        assert_eq!(p.cut(3), "# plan: x\nab\n");
        assert_eq!(p.cut(4), "# plan: x\nab\n");
    }
}

#[derive(Default)]
struct VerifyStats {
    checked: usize,
    accepted: usize,
    fixed: usize,
    fixes: usize,
    rejected_unfixed: usize,
    secs: f64,
}

/// The big model's check of one held segment of the small model's code: accepted as is, or with its fixes applied.
/// Any failure of the check itself lets the code through unchanged (and says so in the log).
async fn verify_segment(
    client: &reqwest::Client,
    cfg: &Config,
    session: &Session,
    tail: &str,
    held: &str,
    in_replace: bool,
    stats: &mut VerifyStats,
) -> String {
    let t = Instant::now();
    let threshold = cfg.verify_threshold.unwrap_or(0.0);
    let placement = if in_replace {
        "as the new lines of the replace block".to_string()
    } else {
        match tail.lines().rev().find(|l| !l.trim().is_empty()) {
            Some(l) if l.trim_start().starts_with("@@") => format!("right after `{}`", l.trim()),
            Some(l) => format!("continuing after the line `{}`", l.trim()),
            None => "at the start of the answer".to_string(),
        }
    };
    let prompt = match crate::verify::render(client, &cfg.server_url, messages(session, &format!("{tail}{held}"))).await {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("verify: could not build the prompt ({e}); typing unchecked");
            return held.to_string();
        }
    };
    let Some(ask) = crate::verify::ask(&prompt, &crate::verify::decide_question(held, &placement)) else {
        tracing::warn!("verify: the chat template is not ChatML; typing unchecked");
        return held.to_string();
    };
    let p = match crate::verify::decide(client, &cfg.server_url, &ask).await {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("verify: the check failed ({e}); typing unchecked");
            return held.to_string();
        }
    };
    stats.checked += 1;
    let lines = held.lines().count();
    if p >= threshold {
        stats.accepted += 1;
        stats.secs += t.elapsed().as_secs_f64();
        info!("verify: {lines} lines, p(yes) {p:.2}: accepted in {:.1} s", t.elapsed().as_secs_f64());
        return held.to_string();
    }
    let fix_prompt = crate::verify::ask(&prompt, &crate::verify::fix_question(held)).unwrap_or_default();
    let out = match crate::verify::fixes(client, &cfg.server_url, &fix_prompt, cfg.verify_fix_tokens).await {
        Ok(reply) => {
            let (text, applied) = crate::verify::apply_fixes(held, &crate::verify::parse_fixes(&reply));
            tracing::debug!("verify: fix reply:\n{reply}");
            if applied > 0 {
                stats.fixed += 1;
                stats.fixes += applied;
            } else {
                stats.rejected_unfixed += 1;
            }
            info!("verify: {lines} lines, p(yes) {p:.2}: {applied} fixes in {:.1} s", t.elapsed().as_secs_f64());
            text
        }
        Err(e) => {
            stats.rejected_unfixed += 1;
            tracing::warn!("verify: p(yes) {p:.2} but the fix request failed ({e})");
            held.to_string()
        }
    };
    stats.secs += t.elapsed().as_secs_f64();
    out
}
