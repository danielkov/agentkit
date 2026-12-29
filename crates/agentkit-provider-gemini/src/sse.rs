//! Minimal Server-Sent Events framer with incremental UTF-8 reassembly.
//!
//! Gemini's `:streamGenerateContent?alt=sse` endpoint emits `data: <json>\n\n`
//! records (LF or CRLF). Buffering raw bytes before UTF-8 validation ensures
//! multi-byte UTF-8 sequences split across HTTP chunk boundaries are decoded
//! without spurious errors.

/// An individual parsed SSE record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SseEvent {
    /// Concatenated `data:` payload lines.
    pub(crate) data: String,
}

/// Chunked byte decoder that frames SSE records safely across arbitrary byte boundaries.
#[derive(Default)]
pub(crate) struct SseDecoder {
    /// Incomplete UTF-8 trailing bytes carried from the previous chunk.
    utf8_tail: [u8; 4],
    utf8_tail_len: u8,
    /// Decoded UTF-8 text not yet framed into a complete SSE record.
    buffer: String,
    read_pos: usize,
    scan_pos: usize,
    /// Malformed bytes followed the last returned records.
    invalid_utf8: bool,
}

impl SseDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes from the HTTP response stream and returns any complete SSE events.
    pub(crate) fn feed_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<Vec<SseEvent>, std::str::Utf8Error> {
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let saved_tail = self.utf8_tail;
        let saved_tail_len = self.utf8_tail_len as usize;
        let mut remaining = bytes;
        if saved_tail_len > 0 {
            let take = (4 - saved_tail_len).min(bytes.len());
            self.utf8_tail[saved_tail_len..saved_tail_len + take].copy_from_slice(&bytes[..take]);
            let total = saved_tail_len + take;
            match std::str::from_utf8(&self.utf8_tail[..total]) {
                Ok(_) => {
                    let mut completed = [0u8; 4];
                    completed[..total].copy_from_slice(&self.utf8_tail[..total]);
                    self.utf8_tail_len = 0;
                    self.push_str(
                        std::str::from_utf8(&completed[..total]).expect("validated UTF-8"),
                    );
                    remaining = &bytes[take..];
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let mut completed = [0u8; 4];
                        completed[..valid_up_to].copy_from_slice(&self.utf8_tail[..valid_up_to]);
                        self.utf8_tail_len = 0;
                        self.push_str(
                            std::str::from_utf8(&completed[..valid_up_to])
                                .expect("prefix up to valid_up_to is valid UTF-8"),
                        );
                        remaining = &bytes[valid_up_to - saved_tail_len..];
                    } else if error.error_len().is_none() {
                        self.utf8_tail_len = total as u8;
                        return Ok(Vec::new());
                    } else {
                        self.utf8_tail_len = 0;
                        return Err(utf8_error_with_tail(
                            &saved_tail[..saved_tail_len],
                            bytes,
                            error,
                        ));
                    }
                }
            }
        }

        match std::str::from_utf8(remaining) {
            Ok(valid) => {
                self.push_str(valid);
            }
            Err(error) => {
                let valid_up_to = error.valid_up_to();
                if valid_up_to > 0 {
                    let valid = std::str::from_utf8(&remaining[..valid_up_to])
                        .expect("prefix up to valid_up_to is valid UTF-8");
                    self.push_str(valid);
                }
                if error.error_len().is_none() {
                    // Incomplete multi-byte sequence at end of chunk; carry forward.
                    let suffix = &remaining[valid_up_to..];
                    self.utf8_tail[..suffix.len()].copy_from_slice(suffix);
                    self.utf8_tail_len = suffix.len() as u8;
                } else {
                    // Deliver complete records first: one may end the response.
                    let events = self.drain_records();
                    if events.is_empty() {
                        return Err(utf8_error_with_tail(
                            &saved_tail[..saved_tail_len],
                            bytes,
                            error,
                        ));
                    }
                    self.invalid_utf8 = true;
                    return Ok(events);
                }
            }
        }

        Ok(self.drain_records())
    }

    /// Whether malformed bytes followed the records just returned by `feed_bytes`.
    pub(crate) fn has_invalid_utf8(&self) -> bool {
        self.invalid_utf8
    }

    fn push_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.read_pos > 0
            && self.buffer.len().saturating_add(text.len()) > self.buffer.capacity()
            && (self.buffer.len() - self.read_pos).saturating_add(text.len())
                <= self.buffer.capacity()
        {
            self.buffer.drain(..self.read_pos);
            self.scan_pos -= self.read_pos;
            self.read_pos = 0;
        }
        self.buffer.push_str(text);
    }

    /// Flushes any trailing record at EOF (if the server omitted the final blank line).
    pub(crate) fn finish(&mut self) -> Result<Vec<SseEvent>, std::str::Utf8Error> {
        if self.utf8_tail_len > 0 {
            let tail_len = self.utf8_tail_len as usize;
            self.utf8_tail_len = 0;
            let _ = std::str::from_utf8(&self.utf8_tail[..tail_len])?;
        }
        let mut out = self.drain_records();
        let remaining = self.buffer[self.read_pos..].trim();
        if !remaining.is_empty()
            && let Some(event) = parse_record(remaining)
        {
            out.push(event);
        }
        self.buffer.clear();
        self.read_pos = 0;
        self.scan_pos = 0;
        Ok(out)
    }

    fn drain_records(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        while let Some((body_end, next_start)) =
            find_record_boundary(&self.buffer, self.read_pos, self.scan_pos)
        {
            let record = self.buffer[self.read_pos..body_end].trim_end_matches(&['\r', '\n'][..]);
            self.read_pos = next_start;
            self.scan_pos = next_start;
            if record.is_empty() {
                continue;
            }
            if let Some(event) = parse_record(record) {
                out.push(event);
            }
        }
        self.scan_pos = self.buffer.len();
        self.compact();
        out
    }

    fn compact(&mut self) {
        if self.read_pos == self.buffer.len() {
            self.buffer.clear();
            self.read_pos = 0;
            self.scan_pos = 0;
        } else if self.read_pos >= 4096 && self.read_pos * 2 >= self.buffer.len() {
            self.buffer.drain(..self.read_pos);
            self.scan_pos -= self.read_pos;
            self.read_pos = 0;
        }
    }
}

fn find_record_boundary(buf: &str, start: usize, scan_pos: usize) -> Option<(usize, usize)> {
    let bytes = buf.as_bytes();
    let mut i = scan_pos.max(start);
    while let Some(offset) = buf[i..].find('\n') {
        let j = i + offset;
        if j > start && bytes[j - 1] == b'\n' {
            return Some((j - 1, j + 1));
        }
        if j >= start + 3 && bytes[j - 3] == b'\r' && bytes[j - 2] == b'\n' && bytes[j - 1] == b'\r'
        {
            return Some((j - 3, j + 1));
        }
        i = j + 1;
    }
    None
}

fn utf8_error_with_tail(
    tail: &[u8],
    chunk: &[u8],
    error: std::str::Utf8Error,
) -> std::str::Utf8Error {
    if tail.is_empty() {
        return error;
    }
    let mut combined = Vec::with_capacity(tail.len() + chunk.len());
    combined.extend_from_slice(tail);
    combined.extend_from_slice(chunk);
    std::str::from_utf8(&combined).unwrap_err()
}

fn parse_record(record: &str) -> Option<SseEvent> {
    let mut first_data: Option<&str> = None;
    let mut extra_data: Vec<&str> = Vec::new();
    for raw_line in record.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let value = rest.strip_prefix(' ').unwrap_or(rest);
            if first_data.is_none() {
                first_data = Some(value);
            } else {
                extra_data.push(value);
            }
        }
    }
    let first = first_data?;
    let data = if extra_data.is_empty() {
        first.to_owned()
    } else {
        let total_len = first.len() + extra_data.iter().map(|line| 1 + line.len()).sum::<usize>();
        let mut buf = String::with_capacity(total_len);
        buf.push_str(first);
        for line in extra_data {
            buf.push('\n');
            buf.push_str(line);
        }
        buf
    };
    Some(SseEvent { data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_crlf_and_lf_records() {
        let mut dec = SseDecoder::new();
        let events = dec
            .feed_bytes(b"data: {\"a\":1}\r\n\r\ndata: {\"b\":2}\n\n")
            .unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, r#"{"a":1}"#);
        assert_eq!(events[1].data, r#"{"b":2}"#);
    }

    #[test]
    fn handles_split_multibyte_utf8_across_chunks() {
        let mut dec = SseDecoder::new();
        let full = "data: {\"text\":\"こんにちは\"}\n\n".as_bytes();
        let split = 17; // mid-character inside UTF-8 sequence
        let first = dec.feed_bytes(&full[..split]).unwrap();
        assert!(first.is_empty());
        let second = dec.feed_bytes(&full[split..]).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].data, r#"{"text":"こんにちは"}"#);
    }

    #[test]
    fn flushes_trailing_record_without_blank_line() {
        let mut dec = SseDecoder::new();
        assert!(dec.feed_bytes(b"data: {\"done\":true}").unwrap().is_empty());
        let tail = dec.finish().unwrap();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].data, r#"{"done":true}"#);
    }

    #[test]
    fn decodes_split_utf8_and_compacts_before_finish() {
        let mut dec = SseDecoder::new();
        let mut stream = String::new();
        for i in 0..80 {
            stream.push_str(&format!(
                "data: {{\"text\":\"こんにちは-{i}-{}\"}}\r\n\r\n",
                "x".repeat(64)
            ));
        }
        stream.push_str("data: {\"tail\":\"🚀\"}");
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(3) {
            events.extend(dec.feed_bytes(chunk).unwrap());
        }
        events.extend(dec.finish().unwrap());
        assert_eq!(events.len(), 81);
        assert_eq!(events[80].data, "{\"tail\":\"🚀\"}");
    }

    #[test]
    fn preserves_utf8_error_offset_after_completing_saved_tail() {
        let mut decoder = SseDecoder::new();
        assert!(decoder.feed_bytes(b"data: \xc3").unwrap().is_empty());
        let error = decoder.feed_bytes(b"\xa9AB\xff").unwrap_err();
        assert_eq!(error.valid_up_to(), 4);
    }
}
