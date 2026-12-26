//! Payload-free diagnostics emitted by inference adapters at retry decisions.
use crate::{HttpResponse, StatusCode};
use std::time::Duration;

/// Allowlisted rejection metadata. Never includes response text or arbitrary headers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HttpRejection {
    pub status: StatusCode,
    /// Opaque correlation ID from request-id or x-request-id, when well formed.
    pub provider_request_id: Option<String>,
    /// AWS correlation ID, separate from the provider support ID.
    pub aws_request_id: Option<String>,
    /// Known provider error type, when the adapter inspected the body.
    pub error_type: Option<&'static str>,
    /// Known reason, when the adapter could classify the rejection.
    pub classification: Option<&'static str>,
}

impl HttpRejection {
    pub fn from_response(response: &HttpResponse) -> Self {
        Self::from_headers(response.status(), response.headers())
    }

    /// Extract the same sanitized metadata for transports such as HTTP upgrades.
    pub fn from_headers(status: StatusCode, headers: &crate::HeaderMap) -> Self {
        let request_id = |name: &str| {
            let value = headers.get(name)?;
            if value.is_sensitive() {
                return None;
            }
            let id = value.to_str().ok()?;
            (id.len() <= 128
                && !id.is_empty()
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')))
            .then(|| id.to_owned())
        };
        Self {
            status,
            provider_request_id: request_id("request-id").or_else(|| request_id("x-request-id")),
            aws_request_id: request_id("x-amzn-requestid"),
            error_type: None,
            classification: None,
        }
    }
}

/// Why the adapter scheduled a retry or surfaced a rejection.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryCause {
    HttpRejection(HttpRejection),
    /// An explicit provider failure delivered inside a successful HTTP stream.
    ProviderFailure,
    Transport,
    StreamIdle,
    StreamInterrupted,
    TruncatedStream,
}

impl RetryCause {
    /// Classify a response stream read failure without retaining the error text.
    pub fn from_stream_error(error: &crate::HttpError) -> Self {
        use crate::HttpError;
        match error {
            HttpError::Timeout {
                operation: "response stream idle",
                ..
            } => RetryCause::StreamIdle,
            HttpError::TruncatedBody { .. } => RetryCause::TruncatedStream,
            _ => RetryCause::StreamInterrupted,
        }
    }
}

/// A scheduled retry (before sleeping) or a terminal HTTP rejection.
/// Cancellation or deadline expiry may prevent a scheduled attempt from running.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RetryObservation {
    pub cause: RetryCause,
    /// Time since the logical request started, including prior retries.
    pub elapsed: Duration,
    /// Zero-based backoff index. An immediate credential refresh uses the current
    /// index without consuming it. Absent for terminal rejections.
    pub retry_number: Option<usize>,
    /// Selected backoff, including any server hint. Absent for terminal rejections.
    pub delay: Option<Duration>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HeaderMap;

    #[test]
    fn request_id_is_bounded_and_does_not_capture_other_headers() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "SECRET".parse().unwrap());
        headers.insert("x-request-id", "req_123-45.6".parse().unwrap());
        headers.insert("x-amzn-requestid", "aws_123".parse().unwrap());
        for invalid in [
            "SECRET".to_owned(),
            String::new(),
            "not an id".into(),
            "a".repeat(129),
        ] {
            let mut id = invalid.parse::<crate::HeaderValue>().unwrap();
            id.set_sensitive(invalid == "SECRET");
            headers.insert("request-id", id);
            let response = HttpResponse::new(
                StatusCode::BAD_REQUEST,
                headers.clone(),
                "SECRET".into(),
                Box::pin(futures_util::stream::empty()),
            );
            let rejection = HttpRejection::from_response(&response);
            assert_eq!(
                rejection.provider_request_id.as_deref(),
                Some("req_123-45.6")
            );
            assert_eq!(rejection.aws_request_id.as_deref(), Some("aws_123"));
            assert!(!format!("{rejection:?}").contains("SECRET"));
        }
    }
}
