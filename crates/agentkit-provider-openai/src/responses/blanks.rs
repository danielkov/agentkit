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
    /// The open string holds a raw control character, which JSON does not allow.
    invalid: bool,
    escape: Escape,
}

/// Progress through an escape sequence, which fragments can split anywhere.
#[derive(Clone, Copy, Default)]
enum Escape {
    #[default]
    None,
    Started,
    Unicode {
        digits: u8,
        value: u16,
    },
}

impl BlankRun {
    /// Adds a fragment and returns whether the arguments now end in a runaway.
    pub(super) fn is_runaway(&mut self, fragment: &str) -> bool {
        for byte in fragment.bytes() {
            self.push(byte);
        }
        let limit = if self.in_string && !self.invalid {
            MAX_BLANKS_IN_STRING
        } else {
            MAX_BLANKS
        };
        self.length > limit
    }

    fn push(&mut self, byte: u8) {
        let blank = match std::mem::take(&mut self.escape) {
            Escape::Started if byte == b'u' => {
                self.escape = Escape::Unicode {
                    digits: 0,
                    value: 0,
                };
                return;
            }
            Escape::Started => {
                self.invalid |= byte < 0x20;
                matches!(byte, b'n' | b'r' | b't')
            }
            Escape::Unicode { digits, value } if byte.is_ascii_hexdigit() => {
                let digit = char::from(byte).to_digit(16).unwrap_or_default() as u16;
                let value = value << 4 | digit;
                if digits < 3 {
                    self.escape = Escape::Unicode {
                        digits: digits + 1,
                        value,
                    };
                    return;
                }
                matches!(value, 0x20 | 0x09 | 0x0a | 0x0d)
            }
            _ if self.in_string && byte == b'\\' => {
                self.escape = Escape::Started;
                return;
            }
            _ => {
                if byte == b'"' {
                    self.in_string = !self.in_string;
                    self.invalid = false;
                }
                self.invalid |= self.in_string && byte < 0x20;
                matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
            }
        };
        self.length = if blank { self.length + 1 } else { 0 };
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
        for (at, c) in arguments.char_indices() {
            let hit = split.is_runaway(&arguments[at..at + c.len_utf8()]);
            assert!(at + c.len_utf8() < arguments.len() || hit == found);
        }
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
    fn a_string_with_raw_control_characters_gets_no_extra_room() {
        let blanks = " ".repeat(MAX_BLANKS + 1);
        for control in ["\n", "\t", "\u{1}", "\\\n"] {
            let open = format!("{{\"script\":\"a{control}return 1{blanks}");
            assert!(runs_away(&open), "{control:?}");
            // The next string starts afresh.
            let next = format!("{{\"script\":\"a{control}\",\"text\":\"{blanks}");
            assert!(!runs_away(&next), "{control:?}");
        }
    }

    #[test]
    fn blanks_that_ended_within_the_fragment_are_kept() {
        let arguments = format!("{{\"a\":{}1}}", " ".repeat(MAX_BLANKS + 1));
        assert!(!BlankRun::default().is_runaway(&arguments));
    }

    #[test]
    fn long_blank_text_is_kept_until_it_is_absurd() {
        for (blank, length) in [
            (" ", 1),
            (r"\n", 1),
            (r"\t", 1),
            (r"\n  ", 3),
            (r"\u0020", 1),
            (r"\u000A\u000d", 2),
        ] {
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
