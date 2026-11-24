//! Splits the model's streamed output into typed code, spoken lines and editor operations, as it streams.
//!
//! Stream format (inside one fenced block, `#` standing for the language's comment marker):
//!   # plan: / # narrate: / # explain: <spoken text>      spoken, never typed
//!   # user: <text>                                       the user's interjection (only ever in the prompt)
//!   @@ insert end | imports | before <name> | after <name>
//!   @@ replace, then <<<<<<< SEARCH / old lines / ======= / new lines / >>>>>>> REPLACE
//!   anything else                                        code, typed at the current position
//!
//! A line is held back only while it could still turn out to be something other than code, so typing
//! starts as soon as possible. Every item carries its offset in the raw stream, so an interrupted run can be
//! cut at exactly what the user has seen.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speech {
    Plan,
    Narrate,
    Explain,
}

#[derive(Debug, PartialEq)]
pub enum Item {
    /// Code to type; `raw_start` is the raw-stream offset of its first byte.
    Code { text: String, raw_start: usize },
    Speak { kind: Speech, text: String, raw_end: usize },
    /// Move the typing position: "end", "imports", "before <name>", "after <name>".
    Insert { at: String },
    /// Replace these existing lines with the code that follows, up to `EndReplace`.
    Replace { search: String },
    EndReplace { raw_end: usize },
    /// Explain mode: point at the part of the file whose first line is `target`.
    Show { target: String, raw_end: usize },
    /// A small Mermaid diagram to render for the user.
    Diagram { source: String, raw_end: usize },
    /// Switch to another file of the repository; what follows (code, edits, shows) applies there.
    Open { path: String, raw_end: usize },
}

enum Op {
    Insert(String),
    Replace,
    Show(String),
    Diagram,
    Open(String),
}

const MARKERS: [&str; 6] = ["//", "/*", "--", ";;", ";", "#"];
const SPEECH: [(&str, Option<Speech>); 4] = [
    ("narrate:", Some(Speech::Narrate)),
    ("explain:", Some(Speech::Explain)),
    ("plan:", Some(Speech::Plan)),
    ("user:", None),
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Class {
    Code,
    Speech(Option<Speech>),
    Op,
    EndMarker,
}

#[derive(Debug, Clone, PartialEq)]
enum Mode {
    Normal,
    /// After `@@ replace`, waiting for `<<<<<<< SEARCH`.
    ExpectSearch,
    Search(String),
    Replace,
    /// Inside `@@ diagram` ... `@@ end`: Mermaid source, collected whole.
    Diagram(String),
}

/// Classify a (possibly incomplete) line. None means "could still become several things".
fn classify(line: &str, mode: &Mode) -> Option<Class> {
    let s = line.trim_start();
    if s.is_empty() {
        return None;
    }
    if *mode == Mode::Replace {
        let end = ">>>>>>> REPLACE";
        if s.starts_with(end) {
            return Some(Class::EndMarker);
        }
        if end.starts_with(s) {
            return None;
        }
    } else if s.starts_with("@@") || s.starts_with("<<<<<<<") || is_stray_marker(s) {
        // A SEARCH marker without its "@@ replace" line is still a replace; a lone separator or end marker
        // (from a block that went wrong) is never typed.
        return Some(Class::Op);
    } else if s == "@" || "<<<<<<<".starts_with(s) || ">>>>>>>".starts_with(s) || s.chars().all(|c| c == '=') {
        return None;
    }
    if *mode == Mode::Normal && could_be_prose(line) {
        return None; // hold it until the line is complete: a sentence is speech, not code
    }
    for m in MARKERS {
        if s.len() < m.len() {
            if m.starts_with(s) {
                return None;
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix(m) {
            let rest = rest.trim_start();
            for (kw, kind) in SPEECH {
                if rest.starts_with(kw) {
                    return Some(Class::Speech(kind));
                }
                if kw.starts_with(rest) {
                    return None;
                }
            }
        }
    }
    Some(Class::Code)
}

/// `=======` or `>>>>>>> REPLACE` outside a replace block.
fn is_stray_marker(s: &str) -> bool {
    let t = s.trim();
    (t.len() >= 5 && t.chars().all(|c| c == '=')) || t.starts_with(">>>>>>>")
}

/// A line at the start of the line that begins with a capital letter and has no code characters (yet) might be a
/// spoken sentence the model forgot to mark (e.g. talking through a diagram). Never valid code at column 0.
fn could_be_prose(line: &str) -> bool {
    let first = line.chars().next();
    first.is_some_and(|c| c.is_ascii_uppercase()) && !line.contains(|c| "=([{_<>\"`;#@".contains(c))
}

/// A whole line that reads as an English sentence rather than code.
fn is_prose(line: &str) -> bool {
    let t = line.trim_end();
    if !could_be_prose(t) {
        return false;
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    let wordy = words.iter().filter(|w| w.trim_matches(|c: char| ",.!?'’:-".contains(c)).chars().all(|c| c.is_alphabetic() || c == '\'' || c == '’' || c == '-')).count();
    words.len() >= 4 && wordy * 10 >= words.len() * 8
}

const IMPORT_KEYWORDS: [&str; 7] = ["import ", "from ", "use ", "#include", "using ", "extern crate ", "package "];

/// After jumping to the imports: Some(true) for an import line, Some(false) for anything else, None while the
/// line could still be either (blank, or a prefix of an import keyword).
fn import_state(line: &str) -> Option<bool> {
    let s = line.trim_start();
    if s.is_empty() {
        return None;
    }
    if IMPORT_KEYWORDS.iter().any(|k| s.starts_with(k)) {
        return Some(true);
    }
    if IMPORT_KEYWORDS.iter().any(|k| k.starts_with(s)) {
        return None;
    }
    Some(false)
}

fn speech_text(line: &str) -> String {
    let after = line.split_once(':').map(|(_, r)| r).unwrap_or("");
    after.trim().trim_end_matches("*/").trim().to_string()
}

fn parse_op(line: &str) -> Option<Op> {
    let body = line.trim().trim_start_matches('@').trim_start();
    let words: Vec<&str> = body.split_whitespace().collect();
    match words.as_slice() {
        ["insert", rest @ ..] if !rest.is_empty() => Some(Op::Insert(rest.join(" "))),
        ["replace", ..] => Some(Op::Replace),
        // keep the quoted line exactly (spacing matters for matching it in the file)
        ["show", ..] => Some(Op::Show(body["show".len()..].trim().to_string())).filter(|_| words.len() > 1),
        ["diagram", ..] => Some(Op::Diagram),
        ["open", path] => Some(Op::Open(path.trim_matches(|c| c == '`' || c == '"' || c == '\'').to_string())),
        _ => None,
    }
}

#[derive(Clone)]
pub struct Splitter {
    line: String,
    line_start: usize,
    raw_len: usize,
    class: Option<Class>,
    mode: Mode,
    /// Typing is at the imports after `@@ insert imports`; the first non-import line goes back to where it was.
    at_imports: bool,
    /// Blank lines seen at the imports, not yet placed: they go with the next line (an import, or the code
    /// after going back, which is usually what they were separating).
    held_blanks: Vec<usize>,
}

/// What the line being received is, as soon as that can be told (used to hand over between two models).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Partial {
    Code,
    Speech,
    Op,
}

impl Splitter {
    /// The kind of the line received so far, once it can be told; None for an empty or still ambiguous line.
    pub fn partial(&self) -> Option<Partial> {
        if self.line.trim().is_empty() {
            return None;
        }
        match self.class {
            Some(Class::Code) => Some(Partial::Code),
            Some(Class::Speech(_)) => Some(Partial::Speech),
            Some(Class::Op) | Some(Class::EndMarker) => Some(Partial::Op),
            None => None,
        }
    }

    /// Inside a multi-line construct (a replace block or a diagram), where a handover would split it.
    pub fn in_block(&self) -> bool {
        self.mode != Mode::Normal
    }

    /// In the new lines of a replace block (after the separator), where the small model may write the code.
    pub fn in_replace(&self) -> bool {
        self.mode == Mode::Replace
    }

    /// Forget the line received so far (it was not typed: only speech or operation lines may be dropped).
    /// Returns its length in bytes, so the caller can remove it from the raw stream too.
    pub fn discard_partial(&mut self) -> usize {
        debug_assert!(self.class != Some(Class::Code));
        let n = self.line.len();
        self.line.clear();
        self.class = None;
        self.raw_len -= n;
        n
    }

    /// `raw_offset`: length of the raw stream that precedes what will be pushed.
    pub fn new(raw_offset: usize) -> Self {
        Splitter {
            line: String::new(),
            line_start: raw_offset,
            raw_len: raw_offset,
            class: None,
            mode: Mode::Normal,
            at_imports: false,
            held_blanks: Vec::new(),
        }
    }

    /// Stop being at the imports: drop held blank lines, or (with `out`) release them as code.
    fn leave_imports(&mut self, out: Option<&mut Vec<Item>>) {
        self.at_imports = false;
        let blanks = std::mem::take(&mut self.held_blanks);
        if let Some(out) = out {
            out.extend(blanks.into_iter().map(|raw_start| Item::Code { text: "\n".into(), raw_start }));
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<Item> {
        let mut out = Vec::new();
        let mut code = String::new();
        let mut code_start = 0usize;
        for ch in chunk.chars() {
            let before = self.raw_len;
            self.raw_len += ch.len_utf8();
            let typing = self.typing_mode();
            if ch == '\n' && self.at_imports && self.mode == Mode::Normal && self.line.trim().is_empty() {
                flush(&mut code, code_start, &mut out);
                self.held_blanks.push(self.line_start);
                self.line.clear();
                self.class = None;
                self.line_start = self.raw_len;
                continue;
            }
            if ch == '\n' {
                match self.class {
                    Some(Class::Code) if typing => {
                        if code.is_empty() { code_start = before; }
                        code.push('\n');
                    }
                    _ => {
                        flush(&mut code, code_start, &mut out);
                        self.finish_line(&mut out);
                    }
                }
                self.line.clear();
                self.class = None;
                self.line_start = self.raw_len;
                continue;
            }
            self.line.push(ch);
            if self.class.is_none() && typing {
                self.class = classify(&self.line, &self.mode);
                if self.class == Some(Class::Code) && self.at_imports && self.mode == Mode::Normal {
                    match import_state(&self.line) {
                        None => self.class = None, // keep holding until it is clear
                        Some(true) => {
                            flush(&mut code, code_start, &mut out);
                            out.extend(self.held_blanks.drain(..).map(|raw_start| Item::Code { text: "\n".into(), raw_start }));
                        }
                        Some(false) => {
                            // The model moved on from imports without saying where: go back, as a person would.
                            flush(&mut code, code_start, &mut out);
                            out.push(Item::Insert { at: "back".into() });
                            self.leave_imports(Some(&mut out));
                        }
                    }
                }
                if self.class == Some(Class::Code) {
                    if code.is_empty() { code_start = self.line_start; }
                    code.push_str(&self.line);
                }
            } else if self.class == Some(Class::Code) && typing {
                if code.is_empty() { code_start = before; }
                code.push(ch);
            }
        }
        flush(&mut code, code_start, &mut out);
        out
    }

    /// Release whatever is still held at end of stream.
    pub fn finish(&mut self) -> Vec<Item> {
        let mut out = Vec::new();
        if !self.line.is_empty() && self.class != Some(Class::Code) {
            if self.typing_mode() && classify(&self.line, &self.mode).is_none() && !self.line.trim().is_empty() {
                // an incomplete line that never resolved: treat it as code
                out.push(Item::Code { text: std::mem::take(&mut self.line), raw_start: self.line_start });
            } else {
                self.finish_line(&mut out);
            }
        }
        if self.mode == Mode::Replace {
            out.push(Item::EndReplace { raw_end: self.raw_len });
        }
        if let Mode::Diagram(src) = &self.mode {
            if !src.trim().is_empty() {
                out.push(Item::Diagram { source: src.trim_end().to_string(), raw_end: self.raw_len });
            }
        }
        self.mode = Mode::Normal;
        out
    }

    fn typing_mode(&self) -> bool {
        matches!(self.mode, Mode::Normal | Mode::Replace)
    }

    /// A complete line that was not typed as code.
    fn finish_line(&mut self, out: &mut Vec<Item>) {
        let line = std::mem::take(&mut self.line);
        match std::mem::replace(&mut self.mode, Mode::Normal) {
            Mode::Diagram(mut src) => {
                let t = line.trim();
                // The model may close with "@@ end", or forget and close the fence instead.
                if t.starts_with("@@") && t.trim_start_matches('@').trim_start().starts_with("end") {
                    out.push(Item::Diagram { source: src.trim_end().to_string(), raw_end: self.raw_len });
                } else if t != "```mermaid" && t != "```" {
                    src.push_str(&line);
                    src.push('\n');
                    self.mode = Mode::Diagram(src);
                } else {
                    self.mode = Mode::Diagram(src);
                }
            }
            Mode::ExpectSearch => {
                if line.trim_start().starts_with("<<<<<<<") {
                    self.mode = Mode::Search(String::new());
                } else if line.trim().is_empty() {
                    self.mode = Mode::ExpectSearch;
                } else if classify(&line, &Mode::Normal) == Some(Class::Code) {
                    // The model left out the SEARCH header: this is already the first old line.
                    self.mode = Mode::Search(format!("{line}\n"));
                } else {
                    // malformed replace: treat the line normally
                    self.line = line;
                    self.class = classify(&self.line, &Mode::Normal).or(Some(Class::Code));
                    if self.class == Some(Class::Code) {
                        out.push(Item::Code { text: format!("{}\n", self.line), raw_start: self.line_start });
                        self.line.clear();
                    } else {
                        self.finish_line(out);
                    }
                }
            }
            Mode::Search(mut buf) => {
                if line.trim() == "=======" {
                    out.push(Item::Replace { search: buf });
                    self.mode = Mode::Replace;
                } else {
                    buf.push_str(&line);
                    buf.push('\n');
                    self.mode = Mode::Search(buf);
                }
            }
            mode @ (Mode::Normal | Mode::Replace) => {
                self.mode = mode;
                if self.class.is_none() && self.mode == Mode::Normal && is_prose(&line) {
                    out.push(Item::Speak { kind: Speech::Narrate, text: line.trim().to_string(), raw_end: self.raw_len });
                    return;
                }
                let class = match self.class.or_else(|| classify(&line, &self.mode)) {
                    // a held capitalised line that turned out not to be a sentence: it is code
                    None if could_be_prose(&line) => Some(Class::Code),
                    other => other,
                };
                match class {
                    Some(Class::Speech(Some(kind))) => {
                        let text = speech_text(&line);
                        if !text.is_empty() {
                            out.push(Item::Speak { kind, text, raw_end: self.raw_len });
                        }
                    }
                    Some(Class::Speech(None)) => {}
                    Some(Class::Op) if is_stray_marker(&line) => {}
                    Some(Class::Op) if line.trim_start().starts_with("<<<<<<<") => {
                        self.leave_imports(None);
                        self.mode = Mode::Search(String::new());
                    }
                    Some(Class::Op) => match parse_op(&line) {
                        Some(Op::Insert(at)) => {
                            self.leave_imports(None);
                            self.at_imports = at.starts_with("imports");
                            out.push(Item::Insert { at });
                        }
                        Some(Op::Replace) => {
                            self.leave_imports(None);
                            self.mode = Mode::ExpectSearch;
                        }
                        Some(Op::Show(target)) => out.push(Item::Show { target, raw_end: self.raw_len }),
                        Some(Op::Diagram) => self.mode = Mode::Diagram(String::new()),
                        Some(Op::Open(path)) => {
                            self.leave_imports(None);
                            out.push(Item::Open { path, raw_end: self.raw_len });
                        }
                        None => {}
                    },
                    Some(Class::EndMarker) => {
                        self.mode = Mode::Normal;
                        out.push(Item::EndReplace { raw_end: self.raw_len });
                    }
                    // blank / undecided line: it is code (e.g. an empty line)
                    Some(Class::Code) | None => {
                        out.push(Item::Code { text: format!("{line}\n"), raw_start: self.line_start })
                    }
                }
            }
        }
    }
}

fn flush(code: &mut String, start: usize, out: &mut Vec<Item>) {
    if !code.is_empty() {
        out.push(Item::Code { text: std::mem::take(code), raw_start: start });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str]) -> Vec<Item> {
        let mut s = Splitter::new(0);
        let mut v: Vec<Item> = chunks.iter().flat_map(|c| s.push(c)).collect();
        v.extend(s.finish());
        let mut merged: Vec<Item> = Vec::new();
        for it in v {
            match (merged.last_mut(), it) {
                (Some(Item::Code { text: a, .. }), Item::Code { text: b, .. }) => a.push_str(&b),
                (_, it) => merged.push(it),
            }
        }
        merged
    }

    #[test]
    fn handover_points_are_visible_mid_line() {
        let mut s = Splitter::new(0);
        s.push("# narrate: Now the cache.\n    def ge");
        assert_eq!(s.partial(), Some(Partial::Code));
        let mut s = Splitter::new(0);
        s.push("x = 1\n# narr");
        assert_eq!(s.partial(), None);             // could still be a comment or speech
        s.push("ate: Next");
        assert_eq!(s.partial(), Some(Partial::Speech));
        assert_eq!(s.discard_partial(), "# narrate: Next".len());
        let mut s = Splitter::new(0);
        s.push("@@ insert e");
        assert_eq!(s.partial(), Some(Partial::Op));
        let mut s = Splitter::new(0);
        s.push("@@ replace\n<<<<<<< SEARCH\n");
        assert!(s.in_block());
    }

    #[test]
    fn open_switches_files() {
        let out = run(&["@@ open weather/cache.py\nx = 1\n@@ open `weather/api.py`\n"]);
        assert!(matches!(&out[0], Item::Open { path, .. } if path == "weather/cache.py"));
        assert!(matches!(&out[2], Item::Open { path, .. } if path == "weather/api.py"));
    }

    #[test]
    fn unmarked_sentences_are_spoken_not_typed() {
        let out = run(&["@@ diagram\ngraph TD\nA-->B\n@@ end\nSo the handler checks the cache first, then calls upstream.\nCACHE = LRUCache(10)\nForecast(city)\n"]);
        assert!(matches!(&out[1], Item::Speak { text, .. } if text.starts_with("So the handler")), "{out:?}");
        let typed: String = out.iter().filter_map(|i| match i { Item::Code { text, .. } => Some(text.as_str()), _ => None }).collect();
        assert_eq!(typed, "CACHE = LRUCache(10)\nForecast(city)\n");
    }

    #[test]
    fn headerless_search_and_stray_markers() {
        let out = run(&["@@ replace\nfrom a import B\n=======\nfrom a import B\nX = 1\n>>>>>>> REPLACE\ny = 2\n"]);
        assert_eq!(out[0], Item::Replace { search: "from a import B\n".into() });
        let typed: String = out.iter().filter_map(|i| match i { Item::Code { text, .. } => Some(text.as_str()), _ => None }).collect();
        assert_eq!(typed, "from a import B\nX = 1\ny = 2\n");
        let out = run(&["x = 1\n=======\n>>>>>>> REPLACE\ny = 2\n"]);
        let typed: String = out.iter().filter_map(|i| match i { Item::Code { text, .. } => Some(text.as_str()), _ => None }).collect();
        assert_eq!(typed, "x = 1\ny = 2\n");
        // "a == b" and "==" inside code are untouched
        let out = run(&["if a == b:\n    pass\n"]);
        assert_eq!(out, vec![Item::Code { text: "if a == b:\n    pass\n".into(), raw_start: 0 }]);
    }

    fn code(t: &str) -> String {
        t.to_string()
    }

    #[test]
    fn speech_ops_and_code_across_chunk_boundaries() {
        let out = run(&["# pl", "an: Start simple.\n@@ ins", "ert end\ndef f():\n    retu", "rn 1\n# expl",
                        "ain: A dict alone cannot order keys.\n"]);
        assert!(matches!(&out[0], Item::Speak { kind: Speech::Plan, text, .. } if text == "Start simple."));
        assert_eq!(out[1], Item::Insert { at: "end".into() });
        assert!(matches!(&out[2], Item::Code { text, .. } if *text == code("def f():\n    return 1\n")));
        assert!(matches!(&out[3], Item::Speak { kind: Speech::Explain, .. }));
    }

    #[test]
    fn replace_block_is_parsed_and_search_is_not_typed() {
        let out = run(&["@@ replace\n<<<<<<< SEARCH\n    return 1\n=======\n    return 2\n>>>>>>> REPLACE\nx = 1\n"]);
        assert_eq!(out[0], Item::Replace { search: "    return 1\n".into() });
        assert!(matches!(&out[1], Item::Code { text, .. } if text == "    return 2\n"));
        assert!(matches!(out[2], Item::EndReplace { .. }));
        assert!(matches!(&out[3], Item::Code { text, .. } if text == "x = 1\n"));
    }

    #[test]
    fn plain_comments_decorators_and_blank_lines_are_code() {
        let out = run(&["# a normal comment\n@app.route('/x')\n\n#include <x>\n"]);
        assert_eq!(out.len(), 1);
        assert!(matches!(&out[0], Item::Code { text, .. } if text == "# a normal comment\n@app.route('/x')\n\n#include <x>\n"));
    }

    #[test]
    fn user_lines_are_silent_and_raw_offsets_track_bytes() {
        let mut s = Splitter::new(10);
        let items = s.push("# user: add expiry\nab\n");
        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], Item::Code { text, raw_start: 29 } if text == "ab\n"));
    }

    #[test]
    fn going_back_after_an_import_jump() {
        let out = run(&["@@ insert imports\nfrom collections import Ordered", "Dict\n\nimport time\n\n\nclass LRU:\n    pass\n"]);
        assert_eq!(out[0], Item::Insert { at: "imports".into() });
        // a blank line between imports stays there; the ones before the class travel back with it
        assert!(matches!(&out[1], Item::Code { text, .. } if text == "from collections import OrderedDict\n\nimport time\n"));
        assert_eq!(out[2], Item::Insert { at: "back".into() });
        assert!(matches!(&out[3], Item::Code { text, .. } if text == "\n\nclass LRU:\n    pass\n"));
    }

    #[test]
    fn show_points_at_a_part_by_its_first_line() {
        let out = run(&["@@ show     def get(self, key):\n# explain: Reading moves the entry to the back.\n"]);
        assert!(matches!(&out[0], Item::Show { target, .. } if target == "def get(self, key):"));
        assert!(matches!(&out[1], Item::Speak { kind: Speech::Explain, .. }));
    }

    #[test]
    fn diagram_block_is_collected_whole() {
        let out = run(&["@@ diagram\ngraph LR\n  A[cached forecast] --> B[LRU cache]\n@@ end\n# narrate: Here's how they connect.\n"]);
        assert!(matches!(&out[0], Item::Diagram { source, .. } if source == "graph LR\n  A[cached forecast] --> B[LRU cache]"));
        assert!(matches!(&out[1], Item::Speak { .. }));
    }

    #[test]
    fn search_marker_without_replace_line_is_a_replace() {
        let out = run(&["# narrate: Add a TTL.\n<<<<<<< SEARCH\n    x = 1\n=======\n    x = 2\n>>>>>>> REPLACE\n"]);
        assert!(matches!(out[0], Item::Speak { .. }));
        assert_eq!(out[1], Item::Replace { search: "    x = 1\n".into() });
        assert!(matches!(&out[2], Item::Code { text, .. } if text == "    x = 2\n"));
        assert!(matches!(out[3], Item::EndReplace { .. }));
    }

    #[test]
    fn code_is_released_before_its_line_ends() {
        let mut s = Splitter::new(0);
        assert!(matches!(&s.push("class LRU")[0], Item::Code { text, .. } if text == "class LRU"));
        assert_eq!(s.push(":\n    #"), vec![Item::Code { text: ":\n".into(), raw_start: 9 }]);
    }
}
