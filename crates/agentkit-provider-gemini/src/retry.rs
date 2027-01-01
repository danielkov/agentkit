//! Sanitized retry observability, Google API error classification, and
//! Gemini `RetryInfo` delay hint parsing.

#[cfg(test)]
use agentkit_loop::{
    ProviderRetryEvent,
    inference::{Fault, Recovery},
};
#[cfg(test)]
use std::sync::Arc;
use std::time::Duration;

use agentkit_loop::{
    LoopError, ProviderClassification, ProviderFailure, ProviderFailureReason, ProviderRoute,
    RetryAccounting, UpstreamErrorKind,
};
use serde_json::Value;

pub(crate) fn provider_error(
    reason: ProviderFailureReason,
    upstream: ProviderClassification,
) -> LoopError {
    LoopError::ProviderFailure(Box::new(ProviderFailure {
        recovery_complete: false,
        route: ProviderRoute::Gemini,
        reason,
        last_attempt_reason: None,
        upstream,
        accounting: RetryAccounting::default(),
    }))
}

pub(crate) fn local_error(reason: ProviderFailureReason) -> LoopError {
    provider_error(reason, ProviderClassification::default())
}

/// Maps Google API canonical `error.status` strings to allowlisted [`UpstreamErrorKind`]s.
fn google_status_kind(status: Option<&str>) -> UpstreamErrorKind {
    match status {
        Some("RESOURCE_EXHAUSTED") => UpstreamErrorKind::RateLimitExceeded,
        Some("UNAVAILABLE") => UpstreamErrorKind::ServiceUnavailableError,
        Some("INTERNAL") => UpstreamErrorKind::ServerError,
        Some("DEADLINE_EXCEEDED") => UpstreamErrorKind::TemporarilyUnavailable,
        Some("UNAUTHENTICATED") => UpstreamErrorKind::Unauthorized,
        Some("PERMISSION_DENIED") => UpstreamErrorKind::PermissionDenied,
        Some("INVALID_ARGUMENT" | "NOT_FOUND" | "FAILED_PRECONDITION" | "OUT_OF_RANGE") => {
            UpstreamErrorKind::InvalidRequestError
        }
        _ => UpstreamErrorKind::Unknown,
    }
}

/// Produces a sanitized, payload-free [`ProviderClassification`] from a parsed Google API error JSON.
pub(crate) fn classify_value(value: &Value, status: Option<u16>) -> ProviderClassification {
    let error = value.get("error").unwrap_or(&Value::Null);
    let raw_status = error.get("status").and_then(Value::as_str);
    let error_type = google_status_kind(raw_status);
    let mut code = error_type;

    if raw_status == Some("RESOURCE_EXHAUSTED") && !quota_can_retry(error) {
        code = UpstreamErrorKind::InsufficientQuota;
    }

    let http_status = status.or_else(|| {
        error
            .get("code")
            .and_then(Value::as_u64)
            .filter(|s| (100..=599).contains(s))
            .map(|s| s as u16)
    });

    if matches!(http_status, Some(400 | 404 | 405 | 413 | 414 | 415 | 422))
        && code == UpstreamErrorKind::Unknown
    {
        code = UpstreamErrorKind::InvalidRequestError;
    }
    if http_status == Some(400)
        && raw_status == Some("INVALID_ARGUMENT")
        && error
            .get("message")
            .and_then(Value::as_str)
            .is_some_and(is_context_length_message)
    {
        code = UpstreamErrorKind::ContextLengthExceeded;
    }

    ProviderClassification {
        error_type,
        code,
        http_status,
    }
}

pub(crate) fn classify_http_body(body: Option<&str>, status: u16) -> ProviderClassification {
    if let Some(body) = body
        && let Ok(value) = serde_json::from_str::<Value>(body)
    {
        return classify_value(&value, Some(status));
    }
    ProviderClassification {
        error_type: match status {
            400 | 404 | 405 | 413 | 414 | 415 | 422 => UpstreamErrorKind::InvalidRequestError,
            401 => UpstreamErrorKind::Unauthorized,
            429 => UpstreamErrorKind::RateLimitExceeded,
            500 => UpstreamErrorKind::ServerError,
            503 => UpstreamErrorKind::ServiceUnavailableError,
            _ => UpstreamErrorKind::Unknown,
        },
        code: UpstreamErrorKind::Unknown,
        http_status: Some(status),
    }
}

/// Recognizes only Gemini's structured `400 INVALID_ARGUMENT` context-length rejections.
/// Message text is inspected here but never retained in the typed failure.
pub(crate) fn context_length_error(body: &str, status: Option<u16>) -> Option<LoopError> {
    if status.is_some_and(|s| s != 400) {
        return None;
    }
    let value: Value = serde_json::from_str(body).ok()?;
    let error = value.get("error")?;
    if error.get("status")?.as_str()? != "INVALID_ARGUMENT" {
        return None;
    }
    if let Some(code) = error.get("code").and_then(Value::as_u64)
        && code != 400
    {
        return None;
    }
    let message = error.get("message")?.as_str()?;
    if !is_context_length_message(message) {
        return None;
    }
    Some(LoopError::ProviderFailure(Box::new(ProviderFailure {
        recovery_complete: false,
        route: ProviderRoute::Gemini,
        reason: ProviderFailureReason::InvalidRequest,
        last_attempt_reason: Some(ProviderFailureReason::InvalidRequest),
        upstream: ProviderClassification {
            error_type: UpstreamErrorKind::InvalidRequestError,
            code: UpstreamErrorKind::ContextLengthExceeded,
            http_status: status.or(Some(400)),
        },
        accounting: RetryAccounting::default(),
    })))
}

fn is_context_length_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    (lower.contains("input token count") && lower.contains("exceeds the maximum number of tokens"))
        || lower.contains("exceeds the maximum number of tokens allowed")
        || lower.contains("request payload size exceeds the limit")
}

// A generic quota failure may replenish. Stop only on evidence that it cannot.
fn quota_can_retry(error: &Value) -> bool {
    if error["message"].as_str().is_some_and(quota_unavailable) {
        return false;
    }
    let Some(details) = error.get("details").and_then(Value::as_array) else {
        return true;
    };
    for detail in details {
        if detail["@type"] != "type.googleapis.com/google.rpc.QuotaFailure" {
            continue;
        }
        let violations = detail["violations"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        for violation in violations {
            let limit = &violation["quotaValue"];
            if limit == "0" || limit == 0 {
                return false;
            }

            for field in ["quotaId", "quotaMetric", "description"] {
                let Some(raw) = violation[field].as_str() else {
                    continue;
                };
                if quota_unavailable(raw) {
                    return false;
                }
            }
        }
    }
    true
}

fn quota_unavailable(raw: &str) -> bool {
    let text = raw.to_ascii_lowercase();
    text.contains("disabled")
        || text.contains("non-replenishing")
        || ["limit:", "limit is", "limit="].iter().any(|prefix| {
            text.split(prefix).skip(1).any(|tail| {
                let value = tail
                    .trim_start()
                    .split(|c: char| !c.is_ascii_digit() && c != '.')
                    .next();
                matches!(value, Some("0" | "0."))
            })
        })
}

/// Extracts `google.rpc.RetryInfo.retryDelay` (e.g. `"15s"` or `"2.5s"`) from a
/// Gemini JSON error envelope when HTTP headers do not carry `Retry-After`.
pub(crate) fn gemini_retry_hint(body: &str) -> Option<Duration> {
    let value: Value = serde_json::from_str(body).ok()?;
    let details = value.pointer("/error/details")?.as_array()?;
    for detail in details {
        if detail.get("@type").and_then(Value::as_str)
            == Some("type.googleapis.com/google.rpc.RetryInfo")
            && let Some(raw) = detail.get("retryDelay").and_then(Value::as_str)
            && let Some(delay) = parse_protobuf_duration(raw)
        {
            return Some(delay);
        }
    }
    None
}

fn parse_protobuf_duration(raw: &str) -> Option<Duration> {
    let number = raw.strip_suffix('s')?;
    let (seconds, nanos) = match number.split_once('.') {
        Some((seconds, fraction)) => {
            if !(1..=9).contains(&fraction.len()) || !fraction.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (
                seconds,
                fraction.parse::<u32>().ok()? * 10u32.pow(9 - fraction.len() as u32),
            )
        }
        None => (number, 0),
    };
    if !seconds.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let seconds = seconds.parse::<u64>().ok()?;
    (seconds <= 315_576_000_000).then(|| Duration::new(seconds, nanos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classifies_only_structured_400_context_length_without_retaining_payload() {
        let body = json!({
            "error": {
                "code": 400,
                "message": "The input token count (1632254) exceeds the maximum number of tokens allowed (1048576). SECRET-PROMPT",
                "status": "INVALID_ARGUMENT"
            }
        })
        .to_string();

        let err = context_length_error(&body, Some(400)).unwrap();
        let failure = err.provider_failure().unwrap();
        assert_eq!(failure.route, ProviderRoute::Gemini);
        assert_eq!(
            failure.upstream.code,
            UpstreamErrorKind::ContextLengthExceeded
        );
        assert!(!format!("{err:?} {err}").contains("SECRET-PROMPT"));

        for status in [401, 403, 429, 500] {
            assert!(context_length_error(&body, Some(status)).is_none());
        }
        for bad in [
            "The input token count exceeds the maximum number of tokens allowed",
            "{}",
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"The input token count exceeds the maximum number of tokens allowed"}}"#,
            r#"{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Invalid JSON payload"}}"#,
        ] {
            assert!(context_length_error(bad, Some(400)).is_none());
        }
    }

    #[test]
    fn retry_info_requires_valid_protobuf_seconds_and_exact_nanoseconds() {
        for raw in [
            "1e8s",
            "-1s",
            "+1s",
            "1.s",
            ".1s",
            "0.0000000001s",
            "315576000001s",
            " 1s",
        ] {
            assert_eq!(parse_protobuf_duration(raw), None, "{raw}");
        }
        assert_eq!(
            parse_protobuf_duration("315576000000.000000001s"),
            Some(Duration::new(315_576_000_000, 1))
        );
    }

    #[test]
    fn parses_google_rpc_retry_info_delay() {
        let body = json!({
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "12.5s"
                    }
                ]
            }
        })
        .to_string();
        assert_eq!(
            gemini_retry_hint(&body),
            Some(Duration::from_millis(12_500))
        );
    }

    #[test]
    fn terminal_http_auth_rejection_replaces_prior_upstream_status() {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let capture = events.clone();
        let tracker = Recovery::new(
            ProviderRoute::Gemini,
            Some(Arc::new(move |event| {
                capture.lock().unwrap().push(event);
            })),
            10,
            Duration::MAX,
            Duration::ZERO,
            Duration::ZERO,
        );
        tracker.started_attempt();
        let prior = provider_error(
            ProviderFailureReason::HttpStatus,
            classify_http_body(None, 429),
        );
        let _ = tracker.decide(Fault::from_error(&prior));
        tracker.started_attempt();
        let terminal = tracker.finish(provider_error(
            ProviderFailureReason::Authentication,
            classify_http_body(None, 403),
        ));
        assert_eq!(
            terminal.provider_failure().unwrap().upstream.http_status,
            Some(403)
        );
        assert!(matches!(
            events.lock().unwrap().last(),
            Some(ProviderRetryEvent::Stopped(f)) if f.upstream.http_status == Some(403)
        ));
    }
}
