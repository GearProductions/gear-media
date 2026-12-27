//! OCIO file rules' matching: glob patterns turned into regular expressions as OCIO does
//! (`FileRules.cpp`: the pattern on the path, the extension case-insensitive when it has no
//! wildcards), and `regex` rules matched against the whole path.

use regex::Regex;
use std::collections::HashMap;
use std::sync::Mutex;

fn compiled(re: &str) -> Option<Regex> {
    static CACHE: Mutex<Option<HashMap<String, Option<Regex>>>> = Mutex::new(None);
    let mut g = CACHE.lock().unwrap();
    g.get_or_insert_with(HashMap::new)
        .entry(re.to_string())
        .or_insert_with(|| Regex::new(re).ok())
        .clone()
}

/// A glob as a regular expression (OCIO's `ConvertToRegularExpression`).
pub fn glob_to_regex(glob: &str, ignore_case: bool) -> String {
    let mut g = glob.to_string();
    if ignore_case && !glob.contains(['[', '*', '?']) {
        g = glob
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    format!("[{}{}]", c.to_ascii_lowercase(), c.to_ascii_uppercase())
                } else {
                    c.to_string()
                }
            })
            .collect();
    }
    let mut out = String::new();
    let chars: Vec<char> = g.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        match c {
            '.' => out.push_str("\\."),
            '?' => out.push('.'),
            '*' => out.push_str(".*"),
            '+' | '^' | '$' | '{' | '}' | '(' | ')' | '|' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '[' => {
                out.push('[');
                while i < chars.len() && chars[i] != ']' {
                    match chars[i] {
                        '!' => out.push('^'),
                        c @ ('+' | '^' | '$' | '{' | '}' | '(' | ')' | '|' | '\\') => {
                            out.push('\\');
                            out.push(c);
                        }
                        c => out.push(c),
                    }
                    i += 1;
                }
                out.push(']');
                i += 1;
            }
            c => out.push(c),
        }
    }
    out
}

/// A file rule's pattern and extension against a path (OCIO's `BuildRegularExpression`).
pub fn rule_match(pattern: &str, extension: &str, path: &str) -> bool {
    let p = if pattern.is_empty() {
        "(.*)".to_string()
    } else {
        format!("({})", glob_to_regex(pattern, false))
    };
    let e = if extension.is_empty() {
        "(\\..*)".to_string()
    } else {
        format!("(\\.{})", glob_to_regex(extension, true))
    };
    compiled(&format!("^({p}{e})$")).is_some_and(|r| r.is_match(path))
}

/// A whole-path match of a rule's regular expression (`std::regex_match`).
pub fn regex_match(re: &str, path: &str) -> bool {
    compiled(&format!("^(?:{re})$")).is_some_and(|r| r.is_match(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules() {
        assert!(rule_match("*", "exr", "C:/a/b.1001.EXR"));
        assert!(rule_match("*", "exr", "/a/b.exr"));
        assert!(!rule_match("*", "exr", "/a/b.png"));
        assert!(rule_match("*renders*", "*", "/x/renders/a.tif"));
        assert!(regex_match(".*\\.([mM][pP]4|[mM][oO][vV])$", "/a/b.mov"));
        assert!(!regex_match(".*\\.([mM][pP]4)$", "/a/b.mov"));
    }
}
