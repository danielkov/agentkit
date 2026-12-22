//! Request-body compression (feature = `compression`).
//!
//! Cerebras accepts `application/json` or `application/vnd.msgpack` bodies,
//! optionally gzip-compressed via `Content-Encoding: gzip`. Only the request
//! path is compressed; responses are always plain JSON.

use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::Value;

use crate::config::{CompressionConfig, RequestEncoding};

/// Encoded request body + content headers.
pub struct Encoded {
    /// Body bytes.
    pub body: Vec<u8>,
    /// `Content-Type` value.
    pub content_type: &'static str,
    /// `Content-Encoding` value (if any).
    pub content_encoding: Option<&'static str>,
}

/// Buffers serialized JSON only up to `threshold - 1` bytes. Once `threshold`
/// bytes are reached, writes fail immediately so callers can switch straight to
/// msgpack without finishing a full JSON serialization, while payloads below
/// `threshold` already have their JSON bytes ready in a single pass.
struct ThresholdJsonBuffer {
    buf: Vec<u8>,
    threshold: usize,
    reached: bool,
}

impl ThresholdJsonBuffer {
    fn new(threshold: usize) -> Self {
        Self {
            buf: Vec::new(),
            threshold,
            reached: false,
        }
    }
}

impl Write for ThresholdJsonBuffer {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) >= self.threshold {
            self.reached = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "compression threshold reached",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Encodes `value` according to the compression configuration. Falls back to
/// plain JSON when the serialized size is below [`CompressionConfig::min_bytes`].
pub fn encode_body(value: &Value, cfg: &CompressionConfig) -> Result<Encoded, String> {
    match cfg.encoding {
        RequestEncoding::Msgpack | RequestEncoding::MsgpackGzip => {
            if cfg.min_bytes > 0 {
                let mut probe = ThresholdJsonBuffer::new(cfg.min_bytes);
                match serde_json::to_writer(&mut probe, value) {
                    Ok(()) => {
                        return Ok(Encoded {
                            body: probe.buf,
                            content_type: "application/json",
                            content_encoding: None,
                        });
                    }
                    Err(_) if probe.reached => {}
                    Err(e) => return Err(format!("json serialize: {e}")),
                }
            }
            let msgpack =
                rmp_serde::to_vec_named(value).map_err(|e| format!("msgpack serialize: {e}"))?;
            if matches!(cfg.encoding, RequestEncoding::Msgpack) {
                Ok(Encoded {
                    body: msgpack,
                    content_type: "application/vnd.msgpack",
                    content_encoding: None,
                })
            } else {
                let body = gzip(&msgpack)?;
                Ok(Encoded {
                    body,
                    content_type: "application/vnd.msgpack",
                    content_encoding: Some("gzip"),
                })
            }
        }
        RequestEncoding::Json => {
            let json_bytes =
                serde_json::to_vec(value).map_err(|e| format!("json serialize: {e}"))?;
            Ok(Encoded {
                body: json_bytes,
                content_type: "application/json",
                content_encoding: None,
            })
        }
        RequestEncoding::JsonGzip => {
            let json_bytes =
                serde_json::to_vec(value).map_err(|e| format!("json serialize: {e}"))?;
            if json_bytes.len() < cfg.min_bytes {
                return Ok(Encoded {
                    body: json_bytes,
                    content_type: "application/json",
                    content_encoding: None,
                });
            }
            let body = gzip(&json_bytes)?;
            Ok(Encoded {
                body,
                content_type: "application/json",
                content_encoding: Some("gzip"),
            })
        }
    }
}

fn gzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .map_err(|e| format!("gzip write: {e}"))?;
    encoder.finish().map_err(|e| format!("gzip finish: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use serde_json::json;
    use std::io::Read;

    fn large_body() -> Value {
        json!({ "data": "x".repeat(8192) })
    }

    #[test]
    fn below_min_bytes_falls_back_to_json() {
        let cfg = CompressionConfig {
            encoding: RequestEncoding::MsgpackGzip,
            min_bytes: 10_000,
        };
        let small = json!({ "hi": "there" });
        let out = encode_body(&small, &cfg).unwrap();
        assert_eq!(out.content_type, "application/json");
        assert!(out.content_encoding.is_none());
        assert!(out.body.capacity() <= 256);
    }

    #[test]
    fn json_gzip_round_trips() {
        let cfg = CompressionConfig {
            encoding: RequestEncoding::JsonGzip,
            min_bytes: 0,
        };
        let body = large_body();
        let out = encode_body(&body, &cfg).unwrap();
        assert_eq!(out.content_type, "application/json");
        assert_eq!(out.content_encoding, Some("gzip"));
        let mut decoded = String::new();
        GzDecoder::new(out.body.as_slice())
            .read_to_string(&mut decoded)
            .unwrap();
        let parsed: Value = serde_json::from_str(&decoded).unwrap();
        assert_eq!(parsed, body);
    }

    #[test]
    fn msgpack_selected() {
        let cfg = CompressionConfig {
            encoding: RequestEncoding::Msgpack,
            min_bytes: 0,
        };
        let out = encode_body(&json!({"a": 1}), &cfg).unwrap();
        assert_eq!(out.content_type, "application/vnd.msgpack");
        assert!(out.content_encoding.is_none());
    }
}
