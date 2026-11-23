//! JSON-lines protocol between the VS Code extension (stdin) and the orchestrator (stdout).
use serde::{Deserialize, Serialize};

/// A file of the user's repository, given to the model as context.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RepoFile {
    pub path: String,
    pub text: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExtensionMessage {
    Request {
        text: String,
        /// The file (same text as the last Prime, so the cached prefix is reused).
        context: Option<String>,
        /// VS Code language id, e.g. "python", "typescriptreact".
        language: Option<String>,
        /// Where to insert, e.g. "line 42, right after: ...".
        #[serde(default)]
        cursor: Option<String>,
        /// Write code, or walk through existing code without changing it.
        #[serde(default)]
        mode: RequestMode,
        /// Step mode: pause after each part and ask whether it makes sense.
        #[serde(default)]
        manual: bool,
        /// The current file's path in the repository, e.g. "weather/api.py".
        #[serde(default)]
        path: Option<String>,
        /// The repository's other (small) files, so the model can read, open and change them.
        #[serde(default)]
        files: Vec<RepoFile>,
    },
    /// Switch between auto and step mode, also in the middle of a run.
    SetMode { manual: bool },
    /// The user is happy to go on after a check-in.
    Continue { id: u64 },
    /// Forget the conversation (the code is left alone).
    Clear,
    /// Keep the prompt prefilled: sent (debounced) when the file changes. With `request` and `cursor` it
    /// pre-bakes a whole known request, so pressing Start begins generating immediately.
    Prime {
        context: Option<String>,
        language: Option<String>,
        #[serde(default)]
        request: Option<String>,
        #[serde(default)]
        cursor: Option<String>,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        files: Vec<RepoFile>,
    },
    /// The user stopped generation (mic pressed, Esc, or typing). `applied` is how many Token messages the
    /// editor actually applied; the orchestrator continues later from exactly that point.
    Interrupt { applied: usize },
    /// What the user said or typed after an interrupt.
    Redirect { text: String },
    /// Recorded speech (16 kHz mono WAV, base64) to transcribe and use as a redirect.
    Interject { audio_wav_b64: String },
    /// The extension finished speaking narration `id`.
    Spoken { id: u64 },
    Ping,
    /// Present an overnight run's saved output (in `dir` on the orchestrator's machine) at human pace.
    Replay { dir: String },
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RequestMode {
    #[default]
    Write,
    Explain,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechKind {
    Plan,
    Narrate,
    Explain,
    Ack,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OrchestratorMessage {
    /// A new generation run begins; the extension drops anything from an older run that arrives before this.
    Start,
    /// Text to type at the typing position, already paced.
    Token { text: String },
    /// Speak this; when `speak` is true the extension must reply `Spoken { id }` once it has finished.
    /// `audio_wav_b64` is the line already synthesized by the neural voice (play it); without it the extension
    /// falls back to its own system voice.
    Narrate {
        id: u64,
        kind: SpeechKind,
        text: String,
        speak: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        audio_wav_b64: Option<String>,
    },
    /// Move the typing position: "end", "imports", "before <name>", "after <name>".
    Insert { at: String },
    /// The following tokens replace these existing lines (whitespace-insensitive match).
    Replace { search: String },
    EndReplace,
    /// Explain mode: highlight the part of the file that starts with this line (it is about to be talked about).
    Show { target: String },
    /// Switch to another file of the repository (create it if it does not exist); what follows applies there.
    Open { path: String },
    /// A small Mermaid diagram (e.g. "graph LR ...") to render in the panel.
    Diagram { source: String },
    /// Step mode: the "does that make sense?" question has been asked; wait for `Continue { id }` (or an
    /// interjection, which is a question or a change).
    CheckIn { id: u64 },
    /// What speech-to-text heard.
    Transcript { text: String },
    /// Measured decode speed of the model for the current run.
    Stats { model_tps: f64 },
    /// What the backend is doing (state: starting | loading | warming | prefilling | ready), with a fraction
    /// done (0..1) when it is measurable: reading the weights into memory, or prefilling a prompt.
    Status {
        state: String,
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        progress: Option<f64>,
    },
    Done,
    Error { message: String },
    Pong,
}
