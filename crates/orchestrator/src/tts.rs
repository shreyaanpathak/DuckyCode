//! Speaks narration sentences and returns when speech has finished, so the pacer can hold typing
//! until the sentence is done. Child processes are killed when the future is dropped (interrupt).
//!
//! TTS=auto (default) | client | piper | say | espeak | powershell | none
//!   client: the editor speaks (on the user's machine, e.g. over Remote-SSH) and acknowledges each sentence.
//!   piper needs PIPER_BIN and PIPER_VOICE; `none` waits for the time speech would take, with no audio.

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::oneshot;
use tracing::{info, warn};

#[derive(Debug, Clone)]
enum Backend {
    Client,
    Piper { bin: String, voice: String, player: Vec<String> },
    Say,
    Espeak(String),
    PowerShell,
    Silent,
}

#[derive(Debug, Clone)]
pub struct Tts {
    backend: Backend,
    /// Client backend: sentences the editor is speaking, completed by `ack`.
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<()>>>>,
}

fn which(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(name))
            .find(|p| p.is_file())
    })
}

fn wav_player() -> Option<Vec<String>> {
    if cfg!(target_os = "macos") {
        return Some(vec!["afplay".into()]);
    }
    if cfg!(target_os = "windows") {
        return Some(vec!["powershell".into()]);
    }
    for (bin, args) in [("paplay", vec![]), ("aplay", vec!["-q"]), ("ffplay", vec!["-nodisp", "-autoexit", "-loglevel", "quiet"])] {
        if which(bin).is_some() {
            let mut v = vec![bin.to_string()];
            v.extend(args.into_iter().map(String::from));
            return Some(v);
        }
    }
    None
}

impl Tts {
    pub fn from_env() -> Self {
        let choice = std::env::var("TTS").unwrap_or_else(|_| "auto".into());
        let piper = || -> Option<Backend> {
            let bin = std::env::var("PIPER_BIN").ok()?;
            let voice = std::env::var("PIPER_VOICE").ok()?;
            Some(Backend::Piper { bin, voice, player: wav_player()? })
        };
        let espeak = || ["espeak-ng", "espeak"].into_iter().find(|b| which(b).is_some()).map(|b| Backend::Espeak(b.into()));
        let backend = match choice.as_str() {
            "client" => Backend::Client,
            "none" => Backend::Silent,
            "piper" => piper().unwrap_or(Backend::Silent),
            "say" => Backend::Say,
            "espeak" => espeak().unwrap_or(Backend::Silent),
            "powershell" => Backend::PowerShell,
            _ => piper()
                .or_else(|| cfg!(target_os = "macos").then_some(Backend::Say))
                .or_else(|| cfg!(target_os = "windows").then_some(Backend::PowerShell))
                .or_else(espeak)
                .unwrap_or(Backend::Silent),
        };
        info!("TTS backend: {backend:?}");
        Tts { backend, pending: Arc::default() }
    }

    /// Synthesize a line with the neural TTS server; returns WAV bytes.
    pub async fn synthesize(url: &str, voice: &str, text: &str) -> Result<Vec<u8>> {
        let resp = crate::inference::client()?
            .post(format!("{url}/tts"))
            .json(&serde_json::json!({ "text": text, "voice": voice }))
            .timeout(Duration::from_secs(20))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("tts server returned {}", resp.status());
        }
        Ok(resp.bytes().await?.to_vec())
    }

    /// Whether the editor does the speaking (and will send `Spoken` acks).
    pub fn is_client(&self) -> bool {
        matches!(self.backend, Backend::Client)
    }

    /// The editor finished speaking sentence `id`.
    pub fn ack(&self, id: u64) {
        if let Some(tx) = self.pending.lock().unwrap().remove(&id) {
            let _ = tx.send(());
        }
    }

    /// Speak sentence `id` (already announced to the editor) and return when it has been spoken.
    pub async fn speak_id(&self, id: u64, text: &str) {
        if !self.is_client() {
            return self.speak(text).await;
        }
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        // A lost ack must not stall typing: give up after well over the time the sentence should take.
        let limit = Self::estimate(text) * 3 + Duration::from_secs(5);
        if tokio::time::timeout(limit, rx).await.is_err() {
            warn!("no Spoken ack for narration {id} within {limit:?}");
        }
        self.pending.lock().unwrap().remove(&id);
    }

    /// Rough duration of a sentence at a calm speaking pace (~150 words/min).
    pub fn estimate(text: &str) -> Duration {
        let words = text.split_whitespace().count().max(1) as f64;
        Duration::from_secs_f64(0.3 + words / 2.5)
    }

    /// Speak `text`; resolves when the audio has finished playing.
    pub async fn speak(&self, text: &str) {
        if let Err(e) = self.speak_inner(text).await {
            warn!("TTS failed ({e}); waiting instead");
            tokio::time::sleep(Self::estimate(text)).await;
        }
    }

    async fn speak_inner(&self, text: &str) -> Result<()> {
        match &self.backend {
            Backend::Client | Backend::Silent => {
                tokio::time::sleep(Self::estimate(text)).await;
                Ok(())
            }
            Backend::Say => run_stdin(Command::new("say"), text).await,
            Backend::Espeak(bin) => {
                let mut c = Command::new(bin);
                c.arg("--stdin");
                run_stdin(c, text).await
            }
            Backend::PowerShell => {
                // Text goes through an env var so it is never parsed as PowerShell code.
                let mut c = Command::new("powershell");
                c.args(["-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:DUCKY_TTS_TEXT)"])
                    .env("DUCKY_TTS_TEXT", text);
                run_stdin(c, "").await
            }
            Backend::Piper { bin, voice, player } => {
                let wav = std::env::temp_dir().join(format!("ducky-{}-{}.wav", std::process::id(), next_id()));
                let _cleanup = RemoveOnDrop(wav.clone());
                let mut c = Command::new(bin);
                c.args(["--model", voice, "--output_file"]).arg(&wav);
                run_stdin(c, text).await?;
                play(player, &wav).await
            }
        }
    }
}

async fn play(player: &[String], wav: &Path) -> Result<()> {
    let mut c = Command::new(&player[0]);
    if player[0] == "powershell" {
        c.args(["-NoProfile", "-Command", "(New-Object Media.SoundPlayer $env:DUCKY_WAV).PlaySync()"])
            .env("DUCKY_WAV", wav);
    } else {
        c.args(&player[1..]).arg(wav);
    }
    run_stdin(c, "").await
}

async fn run_stdin(mut cmd: Command, input: &str) -> Result<()> {
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(input.as_bytes()).await?;
    }
    let status = child.wait().await?;
    if !status.success() {
        bail!("{:?} exited with {status}", cmd.as_std().get_program());
    }
    Ok(())
}

fn next_id() -> u64 {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

struct RemoveOnDrop(PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
