//! Minimal Server-Sent Events framer.
//!
//! Anthropic's streaming Messages API sends `event: <name>\ndata: <json>\n\n`
//! records. We deliberately avoid pulling in a full SSE crate: this framer is
//! ~100 lines and exactly as forgiving as the spec demands (LF or CRLF record
//! terminators, comment lines, multi-line `data:` values).
//!
//! Events produced here are consumed by [`crate::stream::EventTranslator`].

/// An individual parsed SSE record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SseEvent {
    /// Value from the `event:` line, or `"message"` if absent (the SSE spec
    /// default — but Anthropic always names its events so this rarely hits).
    pub(crate) name: String,
    /// Concatenated data payload. Multi-line `data:` values are joined by
    /// newlines per the SSE spec; Anthropic sends one-line JSON payloads.
    pub(crate) data: String,
}

/// Chunked byte decoder that frames SSE records.
///
/// Feed it bytes from the HTTP body stream via [`SseDecoder::feed`]; each call
/// returns any events that became complete. Records are terminated by a blank
/// line (`\n\n` or `\r\n\r\n`).
#[derive(Default)]
pub(crate) struct SseDecoder {
    /// Bytes not yet parsed into a complete record.
    buffer: String,
    read_pos: usize,
    scan_pos: usize,
    utf8_tail: [u8; 4],
    utf8_tail_len: u8,
}

impl SseDecoder {
    // Heartbeats may continue indefinitely. Only the undelimited tail can
    // accumulate across reads; completed records don't consume this allowance.
    pub(crate) fn check_pending_record(&self) -> Result<(), agentkit_loop::LoopError> {
        const MAX_PENDING_BYTES: usize = 16 * 1024 * 1024;
        if self.buffer.len() - self.read_pos > MAX_PENDING_BYTES {
            return Err(agentkit_loop::LoopError::Provider(
                "unfinished SSE record exceeds 16 MiB".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A transport chunk may end inside a Unicode scalar. Retain only its
    /// incomplete suffix; malformed bytes are a permanent protocol error.
    pub(crate) fn feed_bytes(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<SseEvent>, std::str::Utf8Error> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        let saved_tail = self.utf8_tail;
        let saved_tail_len = self.utf8_tail_len as usize;
        let mut remaining = chunk;
        if saved_tail_len > 0 {
            let take = (4 - saved_tail_len).min(chunk.len());
            self.utf8_tail[saved_tail_len..saved_tail_len + take].copy_from_slice(&chunk[..take]);
            let total = saved_tail_len + take;
            match std::str::from_utf8(&self.utf8_tail[..total]) {
                Ok(_) => {
                    let mut completed = [0u8; 4];
                    completed[..total].copy_from_slice(&self.utf8_tail[..total]);
                    self.utf8_tail_len = 0;
                    self.push_str(
                        std::str::from_utf8(&completed[..total]).expect("validated UTF-8"),
                    );
                    remaining = &chunk[take..];
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let mut completed = [0u8; 4];
                        completed[..valid_up_to].copy_from_slice(&self.utf8_tail[..valid_up_to]);
                        self.utf8_tail_len = 0;
                        self.push_str(std::str::from_utf8(&completed[..valid_up_to])?);
                        remaining = &chunk[valid_up_to - saved_tail_len..];
                    } else if error.error_len().is_none() {
                        self.utf8_tail_len = total as u8;
                        return Ok(Vec::new());
                    } else {
                        self.utf8_tail_len = 0;
                        return Err(utf8_error_with_tail(
                            &saved_tail[..saved_tail_len],
                            chunk,
                            error,
                        ));
                    }
                }
            }
        }
        match std::str::from_utf8(remaining) {
            Ok(text) => Ok(self.feed(text)),
            Err(error) => {
                let valid_up_to = error.valid_up_to();
                if valid_up_to > 0 {
                    let valid = std::str::from_utf8(&remaining[..valid_up_to])?;
                    self.push_str(valid);
                }
                let events = self.drain_records();
                if error.error_len().is_none() {
                    let suffix = &remaining[valid_up_to..];
                    self.utf8_tail[..suffix.len()].copy_from_slice(suffix);
                    self.utf8_tail_len = suffix.len() as u8;
                } else if !events
                    .iter()
                    .any(|event| matches!(event.name.as_str(), "message_stop" | "error"))
                {
                    // Only ignore malformed bytes after a complete terminal frame.
                    // Replacement characters could silently change tool arguments.
                    return Err(utf8_error_with_tail(
                        &saved_tail[..saved_tail_len],
                        chunk,
                        error,
                    ));
                }
                Ok(events)
            }
        }
    }

    pub(crate) fn has_incomplete_utf8(&self) -> bool {
        self.utf8_tail_len > 0
    }

    /// Pushes `chunk` onto the decoder's buffer and extracts any records that
    /// have become complete.
    pub(crate) fn feed(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.push_str(chunk);
        self.drain_records()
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

/// Returns `(body_end, next_start)` for the first complete record in
/// `buf[start..]`, starting the terminator scan at `scan_pos.max(start)`.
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
    let mut event_name: Option<&str> = None;
    let mut first_data: Option<&str> = None;
    let mut extra_data: Vec<&str> = Vec::new();
    for raw_line in record.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() || line.starts_with(':') {
            // Comment or spec-blank line inside a record; SSE treats leading
            // `:` as a comment. Anthropic doesn't emit these but be lenient.
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim_start());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let value = rest.strip_prefix(' ').unwrap_or(rest);
            if first_data.is_none() {
                first_data = Some(value);
            } else {
                extra_data.push(value);
            }
        }
        // Ignore other fields (id:, retry:, etc.); Anthropic doesn't use them.
    }
    if event_name.is_none() && first_data.is_none() {
        return None;
    }
    let data = match first_data {
        Some(first) if extra_data.is_empty() => first.to_owned(),
        Some(first) => {
            let total_len =
                first.len() + extra_data.iter().map(|line| 1 + line.len()).sum::<usize>();
            let mut buf = String::with_capacity(total_len);
            buf.push_str(first);
            for line in extra_data {
                buf.push('\n');
                buf.push_str(line);
            }
            buf
        }
        None => String::new(),
    };
    Some(SseEvent {
        name: event_name.unwrap_or("message").to_owned(),
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unfinished_records_accumulate_across_reads() {
        let mut decoder = SseDecoder::new();
        let chunk = vec![b'x'; 1024 * 1024];
        for _ in 0..17 {
            decoder.feed_bytes(&chunk).unwrap();
            decoder.feed_bytes(b"\n\n").unwrap();
            decoder.check_pending_record().unwrap();
        }
        for _ in 0..17 {
            decoder.feed_bytes(&chunk).unwrap();
        }
        assert!(decoder.check_pending_record().is_err());
    }

    #[test]
    fn preserves_terminal_record_before_invalid_utf8() {
        let mut decoder = SseDecoder::new();
        let events = decoder
            .feed_bytes(b"event: message_stop\ndata: {}\n\n\xff")
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "message_stop");
    }

    #[test]
    fn rejects_invalid_tool_arguments_before_terminal_record() {
        let mut decoder = SseDecoder::new();
        let bytes = b"data: {\"arguments\":\"bad\xff\"}\n\nevent: message_stop\ndata: {}\n\n";
        assert!(decoder.feed_bytes(bytes).is_err());
    }

    #[test]
    fn decodes_single_record() {
        let mut dec = SseDecoder::new();
        let events = dec.feed("event: ping\ndata: {}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "ping");
        assert_eq!(events[0].data, "{}");
    }

    #[test]
    fn decodes_across_chunk_boundaries() {
        let mut dec = SseDecoder::new();
        let first = dec.feed("event: ping\nda");
        assert!(first.is_empty());
        let second = dec.feed("ta: {}\n\nevent: ping\ndata: {}\n\n");
        assert_eq!(second.len(), 2);
        assert_eq!(second[0].data, "{}");
    }

    #[test]
    fn decodes_multiline_data() {
        let mut dec = SseDecoder::new();
        let events = dec.feed("event: foo\ndata: line1\ndata: line2\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "line1\nline2");
    }

    #[test]
    fn ignores_comment_lines() {
        let mut dec = SseDecoder::new();
        let events = dec.feed(": keepalive\nevent: ping\ndata: {}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "ping");
    }

    #[test]
    fn handles_crlf_terminators() {
        let mut dec = SseDecoder::new();
        let events = dec.feed("event: ping\r\ndata: {}\r\n\r\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "ping");
    }

    #[test]
    fn decodes_split_utf8_and_mixed_terminators_byte_by_byte() {
        let mut dec = SseDecoder::new();
        let stream =
            "event: content_block_delta\r\ndata: こんにちは🚀\r\n\r\nevent: ping\ndata: {}\n\n"
                .as_bytes();
        let mut events = Vec::new();
        for chunk in stream.chunks(1) {
            events.extend(dec.feed_bytes(chunk).unwrap());
        }
        assert!(!dec.has_incomplete_utf8());
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].name, "content_block_delta");
        assert_eq!(events[0].data, "こんにちは🚀");
        assert_eq!(events[1].name, "ping");
    }

    #[test]
    fn preserves_utf8_error_offset_after_completing_saved_tail() {
        let mut decoder = SseDecoder::new();
        assert!(decoder.feed_bytes(b"data: \xc3").unwrap().is_empty());
        let error = decoder.feed_bytes(b"\xa9AB\xff").unwrap_err();
        assert_eq!(error.valid_up_to(), 4);
    }
}
