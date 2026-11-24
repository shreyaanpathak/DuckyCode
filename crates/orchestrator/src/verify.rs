//! Decision-style verification of the small model's code by the big model (big/small split).
//!
//! The small model's code is held. The big model then answers one yes/no question about it, reading the probability
//! of "yes" from a single generated token. The question is appended as a new user turn after the exact prompt the
//! next continuation will use, so the big model's read of the held code is shared with that continuation through
//! the prompt cache and costs nothing extra. On a "no", the big model writes line-addressed fixes
//! (`@@ fix lines A-B` plus the new lines) instead of rewriting the block.

use anyhow::{bail, Result};
use reqwest::Client;
use serde_json::{json, Value};

/// The exact prompt the chat endpoint builds for `messages` (the assistant turn is continued, not closed).
pub async fn render(client: &Client, url: &str, messages: Value) -> Result<String> {
    let body = json!({"messages": messages, "chat_template_kwargs": {"enable_thinking": false}});
    let resp = client.post(format!("{url}/apply-template")).json(&body).send().await?;
    if !resp.status().is_success() {
        bail!("apply-template returned {}", resp.status());
    }
    let v: Value = resp.json().await?;
    Ok(v["prompt"].as_str().unwrap_or_default().to_string())
}

/// A user turn and the start of the answer after `prompt` (ChatML, as used by the Qwen models). None if the
/// prompt is not ChatML: verification is then skipped rather than guessed.
pub fn ask(prompt: &str, question: &str) -> Option<String> {
    if !prompt.contains("<|im_start|>") {
        return None;
    }
    Some(format!("{prompt}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
}

async fn complete(client: &Client, url: &str, prompt: &str, extra: Value) -> Result<Value> {
    let mut body = json!({"prompt": prompt, "cache_prompt": true, "id_slot": crate::inference::SLOT});
    if let (Some(b), Some(e)) = (body.as_object_mut(), extra.as_object()) {
        b.extend(e.clone());
    }
    let resp = client.post(format!("{url}/completion")).json(&body).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        bail!("completion returned {status}: {}", resp.text().await.unwrap_or_default());
    }
    Ok(resp.json().await?)
}

/// P(yes) / (P(yes) + P(no)) for the first answer token; 0.5 if neither is among the top candidates.
pub async fn decide(client: &Client, url: &str, prompt: &str) -> Result<f64> {
    let v = complete(client, url, prompt, json!({"n_predict": 1, "n_probs": 20, "temperature": 0.0})).await?;
    Ok(p_yes(&v))
}

pub fn p_yes(v: &Value) -> f64 {
    let (mut yes, mut no) = (0.0f64, 0.0f64);
    let first = &v["completion_probabilities"][0];
    let tops = first.get("top_logprobs").or_else(|| first.get("top_probs")).and_then(Value::as_array);
    for t in tops.into_iter().flatten() {
        let p = match (t.get("logprob").and_then(Value::as_f64), t.get("prob").and_then(Value::as_f64)) {
            (Some(lp), _) => lp.exp(),
            (None, Some(p)) => p,
            _ => continue,
        };
        match t["token"].as_str().unwrap_or("").trim().to_lowercase().as_str() {
            "yes" => yes += p,
            "no" => no += p,
            _ => {}
        }
    }
    if yes + no <= 0.0 { 0.5 } else { yes / (yes + no) }
}

/// The big model's fixes, as text (parsed with `parse_fixes`).
pub async fn fixes(client: &Client, url: &str, prompt: &str, max_tokens: u32) -> Result<String> {
    let v = complete(client, url, prompt,
        json!({"n_predict": max_tokens, "temperature": 0.2, "stop": ["@@ done"]})).await?;
    Ok(v["content"].as_str().unwrap_or_default().to_string())
}

pub fn decide_question(held: &str, placement: &str) -> String {
    let lines: Vec<&str> = held.lines().filter(|l| !l.trim().is_empty()).collect();
    let (first, last) = (lines.first().copied().unwrap_or(""), lines.last().copied().unwrap_or(""));
    format!(
        "The last {} lines of your answer above (from `{}` to `{}`) were drafted by a smaller, faster model, {placement}. \
         Are they correct, complete for what they set out to do, consistent with the rest of the code, and in the \
         right place? Answer only yes or no.",
        held.lines().count(), first.trim(), last.trim())
}

pub fn fix_question(held: &str) -> String {
    let numbered: String = held.lines().enumerate().map(|(i, l)| format!("{}: {l}\n", i + 1)).collect();
    format!(
        "Those drafted lines are not right yet. Here they are, numbered:\n{numbered}\nReply only with fixes. For each \
         fix write a line `@@ fix lines A-B` followed by the corrected lines that replace lines A to B (without \
         numbers). To insert lines before line A without removing any, write `@@ fix lines A-{{A-1}}`. To delete \
         lines, give no new lines. Do not repeat lines that are already right. Finish with `@@ done`.")
}

/// (first line, last line, new lines), 1-based and inclusive; last = first - 1 inserts before `first`.
pub type Fix = (usize, usize, Vec<String>);

pub fn parse_fixes(reply: &str) -> Vec<Fix> {
    let mut out: Vec<Fix> = Vec::new();
    for line in reply.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("@@").map(str::trim).and_then(|r| r.strip_prefix("fix lines")) {
            let rest = rest.trim().trim_end_matches(':');
            let (a, b) = match rest.split_once('-') {
                Some((a, b)) => (a.trim().parse().ok(), b.trim().parse().ok()),
                None => (rest.parse().ok(), rest.parse().ok()),
            };
            if let (Some(a), Some(b)) = (a, b) {
                out.push((a, b, Vec::new()));
            } else {
                out.push((0, 0, Vec::new()));   // malformed: its lines are ignored
            }
        } else if t.starts_with("```") {
            continue;
        } else if let Some(f) = out.last_mut() {
            f.2.push(line.to_string());
        }
    }
    for f in out.iter_mut() {
        while f.2.last().is_some_and(|l| l.trim().is_empty()) {
            f.2.pop();   // blank lines before the next fix belong to the reply's layout, not the code
        }
    }
    out.retain(|&(a, b, _)| a >= 1 && b + 1 >= a);
    out
}

/// Apply fixes to `held` (overlapping fixes after the first are dropped); keeps a trailing newline.
pub fn apply_fixes(held: &str, fixes: &[Fix]) -> (String, usize) {
    let mut lines: Vec<String> = held.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut fixes: Vec<&Fix> = fixes.iter().filter(|f| f.0 <= n + 1 && f.1 <= n).collect();
    fixes.sort_by_key(|f| f.0);
    let mut kept: Vec<&Fix> = Vec::new();
    for f in fixes {
        if kept.last().is_none_or(|k| f.0 > k.1) {
            kept.push(f);
        }
    }
    for f in kept.iter().rev() {
        lines.splice(f.0 - 1..f.1, f.2.iter().cloned());
    }
    let mut out = lines.join("\n");
    if held.ends_with('\n') && !out.is_empty() {
        out.push('\n');
    }
    (out, kept.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixes_replace_insert_and_delete() {
        let held = "a\nb\nc\nd\n";
        let fx = parse_fixes("@@ fix lines 2-2\nB\n\n@@ fix lines 4-3\nc2\n@@ fix lines 4-4\n");
        assert_eq!(fx.len(), 3);
        // inserting before line 4 and deleting line 4 do not overlap: both apply
        assert_eq!(apply_fixes(held, &fx), ("a\nB\nc\nc2\n".to_string(), 3));
        // overlapping fixes: the first wins
        let fx = parse_fixes("@@ fix lines 1-3\nx\n@@ fix lines 2-2\ny\n");
        assert_eq!(apply_fixes(held, &fx), ("x\nd\n".to_string(), 1));
        let fx = parse_fixes("```python\n@@ fix lines 1-2\nx = 1\n```\n");
        assert_eq!(apply_fixes(held, &fx).0, "x = 1\nc\nd\n");
        assert!(parse_fixes("@@ fix lines 9-2\nz").is_empty());
    }

    #[test]
    fn yes_probability_from_top_candidates() {
        let v = json!({"completion_probabilities": [{"top_logprobs": [
            {"token": "Yes", "logprob": (0.6f64).ln()}, {"token": "No", "logprob": (0.2f64).ln()},
            {"token": " yes", "logprob": (0.1f64).ln()}, {"token": "Maybe", "logprob": (0.1f64).ln()}]}]});
        assert!((p_yes(&v) - 0.7 / 0.9).abs() < 1e-9);
        assert_eq!(p_yes(&json!({})), 0.5);
    }

    #[test]
    fn question_follows_the_continued_prompt() {
        let p = "<|im_start|>assistant\n```python\nx = 1\n";
        let q = ask(p, "ok?").unwrap();
        assert!(q.starts_with(p) && q.ends_with("</think>\n\n"));
        assert!(ask("plain", "ok?").is_none());
    }
}
