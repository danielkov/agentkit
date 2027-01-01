//! Detects tool arguments that have degenerated into endless white space.
//!
//! Some models occasionally close a call too early and then emit blanks until a limit
//! stops them. Events keep arriving, so no progress timeout notices.

/// Blanks between JSON tokens are only formatting. Shorter runs, seen up to about 900,
/// can still end in a usable call.
const MAX_BLANKS: usize = 4096;
/// Text may hold long stretches of blanks, so a string gets far more room.
const MAX_BLANKS_IN_STRING: usize = 64 * 1024;

/// The white space at the end of the JSON arguments streamed so far.
#[derive(Default)]
pub(super) struct BlankRun {
    length: usize,
    in_string: bool,
    escaped: bool,
    /// The run holds a raw control character, which is invalid inside a JSON string.
    invalid: bool,
}

impl BlankRun {
    /// Adds a fragment and returns whether the arguments have run away.
    pub(super) fn is_runaway(&mut self, fragment: &str) -> bool {
        fragment.bytes().any(|byte| self.push(byte))
    }

    fn push(&mut self, byte: u8) -> bool {
        let blank = if std::mem::take(&mut self.escaped) {
            matches!(byte, b'n' | b'r' | b't')
        } else if self.in_string && byte == b'\\' {
            // Whether this is a blank depends on the next byte.
            self.escaped = true;
            return false;
        } else {
            if byte == b'"' {
                self.in_string = !self.in_string;
            }
            matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
        };
        if !blank {
            self.length = 0;
            self.invalid = false;
            return false;
        }
        self.length += 1;
        self.invalid |= byte.is_ascii_control();
        let limit = if self.in_string && !self.invalid {
            MAX_BLANKS_IN_STRING
        } else {
            MAX_BLANKS
        };
        self.length > limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs_away(arguments: &str) -> bool {
        // Split everywhere: a fragment boundary can fall inside an escape.
        let mut whole = BlankRun::default();
        let mut split = BlankRun::default();
        let found = whole.is_runaway(arguments);
        let bytes = arguments
            .char_indices()
            .map(|(at, c)| &arguments[at..at + c.len_utf8()]);
        assert_eq!(
            bytes.fold(false, |hit, part| split.is_runaway(part) || hit),
            found
        );
        found
    }

    #[test]
    fn endless_blanks_between_tokens_are_a_runaway() {
        for blank in [" ", "\n", "\r\n", "\t", " \n"] {
            let blanks = blank.repeat(MAX_BLANKS + 1);
            for start in [
                "",
                "{",
                r#"{"script":"return 1""#,
                r#"{"a":"\\"}"#,
                r#"{"a":"\""}"#,
            ] {
                assert!(
                    runs_away(&format!("{start}{blanks}")),
                    "{start:?} {blank:?}"
                );
            }
        }
    }

    #[test]
    fn raw_line_breaks_in_an_open_string_are_a_runaway() {
        assert!(runs_away(&format!(
            "{{\"script\":\"return{}",
            "\n".repeat(MAX_BLANKS + 1)
        )));
    }

    #[test]
    fn long_blank_text_is_kept_until_it_is_absurd() {
        for blank in [" ", r"\n", r"\t", r"\n  "] {
            let length = blank.replace('\\', "").len();
            let text = blank.repeat(20 * 1024 / length);
            assert!(
                !runs_away(&format!(r#"{{"text":"a{text}b","more":"{text}"}}"#)),
                "{blank:?}"
            );
            let text = blank.repeat(MAX_BLANKS_IN_STRING / length + 1);
            assert!(runs_away(&format!(r#"{{"text":"a{text}"#)), "{blank:?}");
        }
    }

    #[test]
    fn indented_arguments_are_not_a_runaway() {
        let rows: Vec<_> = (0..500)
            .map(|n| serde_json::json!({"n": n, "deep": [[[n]]]}))
            .collect();
        assert!(!runs_away(&serde_json::to_string_pretty(&rows).unwrap()));
    }
}
