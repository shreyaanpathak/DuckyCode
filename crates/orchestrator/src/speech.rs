//! Turns a narration line into something that sounds right when spoken: no code symbols, identifiers read
//! as words, complexity notation in plain English. Applied to everything the voice says (and the captions).

use regex::Regex;
use std::sync::OnceLock;

struct Rules {
    big_o: Vec<(Regex, &'static str)>,
    call_args: Regex,
    dunder: Regex,
    dotted: Regex,
    snake: Regex,
    camel: Regex,
    acronym: Regex,
    symbols: Regex,
    spaces: Regex,
    space_before_punct: Regex,
}

fn rules() -> &'static Rules {
    static R: OnceLock<Rules> = OnceLock::new();
    R.get_or_init(|| {
        let r = |p: &str| Regex::new(p).expect("valid regex");
        Rules {
            big_o: vec![
                (r(r"O\(\s*1\s*\)"), "constant time"),
                (r(r"O\(\s*n\s*log\s*n\s*\)"), "n log n time"),
                (r(r"O\(\s*log\s*n\s*\)"), "logarithmic time"),
                (r(r"O\(\s*n\s*(\^\s*2|²|\*\s*n)\s*\)"), "quadratic time"),
                (r(r"O\(\s*n\s*\)"), "linear time"),
            ],
            call_args: r(r"\b([A-Za-z_][\w.]*)\([^()]*\)"),
            dunder: r(r"__(\w+?)__"),
            dotted: r(r"([A-Za-z_])\.([A-Za-z_])"),
            snake: r(r"([A-Za-z0-9])_+([A-Za-z0-9])"),
            camel: r(r"([a-z0-9])([A-Z])"),
            acronym: r(r"([A-Z]+)([A-Z][a-z])"),
            symbols: r(r"[`{}\[\]<>|\\#*~^$@;=()]"),
            spaces: r(r"\s+"),
            space_before_punct: r(r"\s+([,.!?:])"),
        }
    })
}

pub fn speakable(text: &str) -> String {
    let r = rules();
    let mut s = text.replace("e.g.", "for example").replace("i.e.", "that is").replace("etc.", "and so on");
    for (re, words) in &r.big_o {
        s = re.replace_all(&s, *words).into_owned();
    }
    for (op, words) in [("==", " equals "), ("!=", " is not "), ("<=", " at most "), (">=", " at least "),
                        ("->", " to "), ("=>", " to "), ("&&", " and "), ("||", " or ")] {
        s = s.replace(op, words);
    }
    s = r.call_args.replace_all(&s, "$1").into_owned();
    s = r.dunder.replace_all(&s, "$1").into_owned();
    s = r.dotted.replace_all(&s, "$1 $2").into_owned();
    // snake_case and camelCase can chain (a_b_c), so repeat until stable.
    loop {
        let next = r.snake.replace_all(&s, "$1 $2").into_owned();
        if next == s { break; }
        s = next;
    }
    s = r.acronym.replace_all(&s, "$1 $2").into_owned();
    s = r.camel.replace_all(&s, "$1 $2").into_owned();
    s = r.symbols.replace_all(&s, " ").into_owned();
    s = r.spaces.replace_all(&s, " ").into_owned();
    s = r.space_before_punct.replace_all(&s, "$1").into_owned();
    s.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_becomes_words() {
        assert_eq!(speakable("I use move_to_end so get() stays O(1)."), "I use move to end so get stays constant time.");
        assert_eq!(speakable("popitem(last=False) drops the oldest"), "popitem drops the oldest");
        assert_eq!(speakable("The LRUCache wraps self.cache in __init__"), "The LRU Cache wraps self cache in init");
        assert_eq!(speakable("call `fetchForecast` if ttl == 60, e.g. on a miss"), "call fetch Forecast if ttl equals 60, for example on a miss");
    }

    #[test]
    fn plain_sentences_are_untouched() {
        let s = "Okay, so first I'll check whether we've seen this city before.";
        assert_eq!(speakable(s), s);
    }
}
