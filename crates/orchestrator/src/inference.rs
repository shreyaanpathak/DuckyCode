use anyhow::{bail, Result};
use futures::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tracing::debug;

/// Kept byte-identical across requests: it is the head of every prompt, so it stays in the prompt cache.
/// The system prompt. `DUCKY_PROMPT_FILE` swaps in a candidate prompt for testing, without changing the default.
fn system_prompt() -> String {
    std::env::var("DUCKY_PROMPT_FILE").ok().and_then(|f| std::fs::read_to_string(f).ok())
        .unwrap_or_else(|| SYSTEM_PROMPT.to_string())
}

const SYSTEM_PROMPT: &str = "You are a calm senior developer pair-programming out loud, typing into the user's editor. The user message shows the file, where the cursor is, and the request. Build the code the way a person would, so the user understands why it ends up the way it does.\n\
\n\
How you work:\n\
- Your first line is a `# plan:` line: one or two spoken sentences on how you will approach it. Then build exactly what the plan says: never switch to a different approach or data structure on your own (for example, if the plan says a dictionary and a linked list, write those, not a library shortcut); only the user can change the approach.\n\
- Start with the core idea in its simplest working form. Add helpers, classes and imports at the moment you first need them, in the place they belong in the file.\n\
- Before a non-obvious part (a data-structure choice, an algorithm, a subtle edge case), write an `# explain:` line with one to three spoken sentences giving the intuition, then write it.\n\
- Before every other block write a `# narrate:` line with one short sentence.\n\
- Keep the talking short and get to the code: never more than two spoken lines in a row before writing code, and never make the same point twice (if you already said why something is constant time, do not say it again). Short does not mean terse: every spoken line is still a full, relaxed sentence, as described below, never a code summary like \"get moves the item to the end\".\n\
- When you notice a real problem with what you wrote (an edge case, performance, robustness), say so in a narrate line and fix it with a replace.\n\
- A `# user:` line means the user just interrupted you, and the user is in charge. Do what they ask, even if you would have chosen differently: you may mention a trade-off in one short sentence, but then make the change right away. If the change touches code that is already written (a default value belongs in the function's signature, a renamed variable everywhere it is used), edit those exact lines with replace before carrying on. Remove anything the change leaves unused, such as an import you no longer need. Never argue or keep your original approach against their request.\n\
- If a `# user:` line is a question rather than a request for a change, answer it in one or two spoken lines and then carry on exactly where you left off, without changing the code and without retyping a line that is already in the file. If you had already finished, just answer: write no code unless they ask for some.\n\
- If the user seems confused, or asks how the pieces fit together, first draw a small diagram: a line `@@ diagram`, then a Mermaid flowchart (for example `graph LR` and lines like `A[cached forecast] --> B[LRU cache]`, at most twelve boxes, labels in plain words rather than code names), then a line `@@ end`. Then talk them through it in two or three `# narrate:` lines (spoken, never plain text), following the arrows, and carry on.\n\
\n\
Repositories: the user message may list other files of the repository before the open file. Put new code \
where it belongs: a new module in its own file, the change that uses it where it is used. Before writing in or \
showing a part of a file other than the one you are in, write `@@ open <its path>` (the editor switches to it), \
and say in a narrate line which file you are going to and why. Keep each step small and stay in a file until \
you are done there.

Explain mode (the request says so): do not write or change any code at all. Walk the user through the code in the file, or the part they point at, in the order a person would explain it, NOT the order of the file. Start from what the code is for and the place someone actually uses it (the function they would call, or the main entry point), then follow what happens when it runs: show the helper or data structure it leans on the moment it comes up, and leave small details and setup (imports, constants, constructors) until they matter or skip them. So for a cache in front of a slow function, start at the function people call, then the cache it checks, then how the cache finds and evicts entries. Before talking about a part, write `@@ show <the part's first line, copied exactly from the file>` (after `@@ open <path>` if the part is in another \
file: follow the code across files, for example from a handler into the client it calls), then one to three spoken lines on what it does and why it is written that way. Begin with a plan line giving the big picture and end with exactly one summary sentence. Each part gets something new: do not repeat a point you already made about an earlier part.\n\
\n\
Spoken lines are what you would actually say out loud to a colleague sitting next to you: relaxed, first person, contractions, short sentences, now and then a natural \"okay\", \"so\" or \"alright\". Describe code ideas in plain words and never write code in them: no symbols, brackets, underscores, or function and variable names. For example say \"so now I'll drop whichever entry we used least recently\", not \"popitem with last equals False\"; say \"that keeps lookups constant time\", not \"O(1) get\"; say \"okay, let's remember when each entry was stored\", not \"add a timestamp field to self.cache\".\n\
Use the file's line comment syntax for these lines (`#` in Python, `//` in JavaScript, Rust, Go and similar).\n\
\n\
Operations, written in the order you perform them, before the code they apply to:\n\
@@ open <path>            switch to another file of the repository, creating it if it does not exist; the \
operations and code that follow apply to that file, until the next open\n\
@@ insert end             code goes at the end of the file\n\
@@ insert imports         an import, added at the top when you first need it\n\
@@ insert before <name>   code goes just above the function or class <name>\n\
@@ insert after <name>    code goes just below the function or class <name>\n\
@@ show <first line>      explain mode only: point at the part of the file you are about to talk about\n\
@@ replace                followed by\n\
<<<<<<< SEARCH\n\
<exact existing lines>\n\
=======\n\
<new lines>\n\
>>>>>>> REPLACE\n\
\n\
Write everything inside one fenced code block, and write only new code: the file is already in the editor. \
With several files it is still one block: switch files only with `@@ open`, never by closing the block and starting \
another. The cursor is in the open file; if the first code you write belongs in a different file (for example a \
new module), your first operation is `@@ open` for that file. To change a function or class that already exists, \
use `@@ replace` on its lines; never insert a second definition with the same name. Import every name a file uses from another module, \
type hints included, when you first use it.";

/// What the user asked for, and the raw model stream already shown for it.
#[derive(Debug, Clone, Default)]
pub struct Session {
    pub request: String,
    /// The file (or a window of it aligned to fixed boundaries), independent of the cursor so it stays cached.
    pub context: Option<String>,
    pub language: Option<String>,
    /// Where the cursor is, e.g. "line 42, right after: ...". Comes after the file in the prompt.
    pub cursor: Option<String>,
    /// Raw model output the user has seen (cut at a line boundary); a continuation starts from here.
    pub kept: String,
    /// Explain mode: walk through existing code, never change it.
    pub explain: bool,
    /// The current file's path in the repository.
    pub path: Option<String>,
    /// The repository's other files.
    pub files: Vec<vscode_bridge::RepoFile>,
    /// Replay: output generated earlier (e.g. overnight), presented at human pace instead of asking the model.
    pub replay: Option<String>,
}

fn fence_lang(id: Option<&str>) -> &str {
    match id {
        Some("typescriptreact") => "tsx",
        Some("javascriptreact") => "jsx",
        Some("plaintext") | None => "",
        Some(other) => other,
    }
}

/// Line comment marker for a VS Code language id.
pub fn comment(language: Option<&str>) -> &'static str {
    match language.unwrap_or("") {
        "python" | "ruby" | "shellscript" | "perl" | "r" | "yaml" | "toml" | "dockerfile" | "makefile"
        | "powershell" | "julia" | "elixir" | "nim" => "#",
        "sql" | "lua" | "haskell" | "ada" => "--",
        "lisp" | "clojure" | "scheme" => ";;",
        _ => "//",
    }
}

/// The cacheable head of the user message: identical for every request against the same file.
fn file_block(context: Option<&str>, lang: &str) -> String {
    match context.filter(|c| !c.trim().is_empty()) {
        Some(ctx) => format!("File:\n```{lang}\n{ctx}\n```"),
        None => "File: (empty)".to_string(),
    }
}

/// The assistant turn's prefill: everything already shown plus `tail`.
pub fn assistant_prefill(s: &Session, tail: &str) -> String {
    format!("```{}\n{}{tail}", fence_lang(s.language.as_deref()), s.kept)
}

/// Messages for a session. The assistant turn is prefilled with everything already shown plus `tail`, so
/// the model continues the same stream and every earlier token is a cache hit.
pub fn messages(s: &Session, tail: &str) -> Value {
    let lang = fence_lang(s.language.as_deref());
    let mut user = repo_block(&s.files, s.path.as_deref(), s.context.as_deref(), lang);
    if let Some(cursor) = s.cursor.as_deref() {
        user.push_str(&format!("\n\nCursor: {cursor}"));
    }
    let label = if s.explain { "Request (explain mode)" } else { "Request" };
    user.push_str(&format!("\n\n{label}: {}", s.request));
    json!([
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant_prefill(s, tail)},
    ])
}

/// `[system, file]`: the part of the prompt that only changes when the file does.
pub fn file_messages(s: &Session) -> Value {
    let lang = fence_lang(s.language.as_deref());
    json!([
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": repo_block(&s.files, s.path.as_deref(), s.context.as_deref(), lang)},
    ])
}

/// The repository's other files (they change least, so they come first and stay cached), then the open file.
fn repo_block(files: &[vscode_bridge::RepoFile], path: Option<&str>, context: Option<&str>, lang: &str) -> String {
    let mut out = String::new();
    if !files.is_empty() {
        out.push_str("Other files in the repository:\n\n");
        for f in files {
            let flang = fence_lang_for_path(&f.path).unwrap_or(lang);
            out.push_str(&format!("{}:\n```{flang}\n{}\n```\n\n", f.path, f.text.trim_end()));
        }
    }
    let block = file_block(context, path.and_then(fence_lang_for_path).unwrap_or(lang));
    match path {
        Some(p) => out.push_str(&block.replacen("File:", &format!("Open file ({p}):"), 1)),
        None => out.push_str(&block),
    }
    if path.is_some_and(is_doc_path) {
        out.push_str("\n\n(The open file is documentation: it is just what the user has open. Do not write in it unless \
            asked; begin with `@@ open` of the file you will change or explain.)");
    }
    out
}

fn is_doc_path(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    [".md", ".txt", ".rst", ".markdown"].iter().any(|e| p.ends_with(e)) || p.ends_with("readme")
}

fn fence_lang_for_path(path: &str) -> Option<&'static str> {
    Some(match path.rsplit('.').next()? {
        "py" => "python",
        "js" => "javascript",
        "ts" => "typescript",
        "rs" => "rust",
        "go" => "go",
        "md" => "markdown",
        "toml" => "toml",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        _ => return None,
    })
}

/// llama-server is on the local machine or the cluster network, so system HTTP proxies must not apply.
/// If the server requires an API key (LLAMA_API_KEY, or ~/.duckycode/api_key), every request carries it.
pub fn client() -> Result<Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    let key = std::env::var("LLAMA_API_KEY").ok().filter(|k| !k.is_empty()).or_else(|| crate::config::shared_file("api_key"));
    if let Some(key) = key {
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    Ok(Client::builder()
        .no_proxy()
        .default_headers(headers)
        .timeout(std::time::Duration::from_secs(3600))
        .build()?)
}

pub enum Health {
    Ready,
    /// The server answers but is still loading the model (llama-server replies 503).
    Loading,
    /// Nothing listening yet (still reading the model into memory, or not started).
    Down,
}

pub async fn health(base_url: &str) -> Health {
    let Ok(client) = client() else { return Health::Down };
    match client.get(format!("{base_url}/health")).timeout(std::time::Duration::from_secs(5)).send().await {
        Ok(r) if r.status().is_success() => Health::Ready,
        Ok(_) => Health::Loading,
        Err(_) => Health::Down,
    }
}

/// Every request uses the same llama-server slot, because the prompt cache lives per slot.
pub(crate) const SLOT: u32 = 0;

/// Prefill `messages` into the slot's cache, generating a single throwaway token. Used to keep the file
/// cached, to pre-bake a known request, to pay the first-request cost at startup, and to prefill an
/// interjection's prefix while the user is still talking.
pub async fn prefill(base_url: &str, messages: Value) -> Result<()> {
    prefill_with_progress(base_url, messages, None, "").await
}

/// Prefill, reporting how far along it is (the editor shows it as a filling ring).
pub async fn prefill_with_progress(
    base_url: &str,
    messages: Value,
    status: Option<&mpsc::Sender<vscode_bridge::OrchestratorMessage>>,
    what: &str,
) -> Result<()> {
    let body = json!({
        "messages": messages,
        "max_tokens": 1,
        "cache_prompt": true,
        "id_slot": SLOT,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    stream_collect(base_url, body, status, what).await.map(|_| ())
}

/// A streamed completion collected whole, with prompt progress sent as status updates.
async fn stream_collect(
    base_url: &str,
    mut body: Value,
    status: Option<&mpsc::Sender<vscode_bridge::OrchestratorMessage>>,
    what: &str,
) -> Result<String> {
    body["stream"] = json!(true);
    body["return_progress"] = json!(true);
    let resp = client()?.post(format!("{base_url}/v1/chat/completions")).json(&body).send().await?;
    if !resp.status().is_success() {
        let code = resp.status();
        bail!("llama-server returned {code}: {}", resp.text().await.unwrap_or_default());
    }
    let mut stream = resp.bytes_stream();
    let (mut buf, mut text, mut last_pct) = (Vec::<u8>::new(), String::new(), -100i64);
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk?);
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                return Ok(text);
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(err) = v.get("error") {
                bail!("llama-server error: {err}");
            }
            if let (Some(p), Some(status)) = (v.get("prompt_progress"), status) {
                if let Some(msg) = progress_status(p, &mut last_pct, what) {
                    let _ = status.send(msg).await;
                }
            }
            if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                text.push_str(t);
            }
        }
    }
    Ok(text)
}

/// A "prefilling, X%" status from llama-server's prompt_progress (`processed` includes the cached prefix).
fn progress_status(p: &Value, last_pct: &mut i64, what: &str) -> Option<vscode_bridge::OrchestratorMessage> {
    let (total, cache, processed) = (p["total"].as_i64().unwrap_or(0), p["cache"].as_i64().unwrap_or(0), p["processed"].as_i64().unwrap_or(0));
    let (todo, done) = ((total - cache).max(0), (processed - cache).max(0));
    let pct = if todo > 0 { done * 100 / todo } else { 100 };
    if todo == 0 || (pct - *last_pct < 5 && pct < 100) {
        return None;
    }
    *last_pct = pct;
    Some(vscode_bridge::OrchestratorMessage::Status {
        state: "prefilling".into(),
        text: format!("{what}: {pct}% ({done} of {todo} new tokens, {cache} already cached)"),
        progress: Some(done as f64 / todo as f64),
    })
}

/// Save or restore the slot's prompt cache to/from a file in the server's --slot-save-path folder.
pub async fn slot_file(base_url: &str, action: &str, filename: &str) -> Result<()> {
    let resp = client()?
        .post(format!("{base_url}/slots/{SLOT}?action={action}"))
        .json(&json!({ "filename": filename }))
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        bail!("slot {action} failed ({status}): {}", resp.text().await.unwrap_or_default());
    }
    Ok(())
}

/// The model the server has loaded (part of the fingerprint of a saved prompt cache).
pub async fn model_id(base_url: &str) -> String {
    let Ok(c) = client() else { return String::new() };
    match c.get(format!("{base_url}/v1/models")).send().await {
        Ok(r) => r.json::<Value>().await.ok().and_then(|v| v["data"][0]["id"].as_str().map(String::from)).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// Prefill `messages` and generate the rest of the current line (used to pre-bake the opening plan sentence,
/// so a demo can start speaking the instant Start is pressed). The line stays in the slot's cache.
/// `prefill` is the assistant prefill: a non-streamed reply echoes it before the continuation, so it is removed.

pub async fn complete_line_with_progress(
    base_url: &str,
    messages: Value,
    prefill: &str,
    status: Option<&mpsc::Sender<vscode_bridge::OrchestratorMessage>>,
) -> Result<String> {
    let body = json!({
        "messages": messages,
        "max_tokens": 96,
        "stop": ["\n"],
        "temperature": 0.3,
        "cache_prompt": true,
        "id_slot": SLOT,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let content = stream_collect(base_url, body, status, "Reading the code").await?;
    let content = content.as_str();
    let line = content.strip_prefix(prefill).unwrap_or(content);
    if line.contains('\n') || line.contains("```") {
        bail!("unexpected completion (the prefill was not continued): {content:?}");
    }
    Ok(line.to_string())
}

/// Transcribe a WAV with the speech server's Whisper (`POST /stt`), returning the text.
pub async fn transcribe(speech_url: &str, wav: Vec<u8>) -> Result<String> {
    let resp = client()?
        .post(format!("{speech_url}/stt"))
        .header(reqwest::header::CONTENT_TYPE, "audio/wav")
        .body(wav)
        .timeout(std::time::Duration::from_secs(60))
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        bail!("speech server returned {status}: {}", resp.text().await.unwrap_or_default());
    }
    let v: Value = resp.json().await?;
    Ok(v["text"].as_str().unwrap_or("").trim().to_string())
}

/// Stream content deltas from llama-server's OpenAI-compatible chat endpoint into `tx`, reporting prefill
/// progress to the editor through `status`. Dropping this future closes the connection, which makes
/// llama-server stop generating.
pub async fn stream_chat(
    client: &Client,
    base_url: &str,
    messages: Value,
    max_tokens: u32,
    tx: mpsc::UnboundedSender<String>,
    status: mpsc::Sender<vscode_bridge::OrchestratorMessage>,
) -> Result<()> {
    let body = json!({
        "messages": messages,
        "stream": true,
        "return_progress": true,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "top_p": 0.9,
        "stop": ["\n```"],
        "cache_prompt": true,
        "id_slot": SLOT,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&body)
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        bail!("llama-server returned {status}: {}", resp.text().await.unwrap_or_default());
    }

    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut last_pct: i64 = -100;
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk?);
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                return Ok(());
            }
            let v: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(e) => {
                    debug!("skipping SSE line ({e}): {data}");
                    continue;
                }
            };
            if let Some(err) = v.get("error") {
                bail!("llama-server error: {err}");
            }
            if let Some(p) = v.get("prompt_progress") {
                if let Some(msg) = progress_status(p, &mut last_pct, "Reading your code") {
                    let _ = status.send(msg).await;
                }
            }
            if let Some(text) = v["choices"][0]["delta"]["content"].as_str() {
                if !text.is_empty() && tx.send(text.to_string()).is_err() {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}
