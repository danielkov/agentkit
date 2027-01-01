use super::*;

/// The private endpoint sends independent reset windows, sometimes as
/// compound durations. Normalize before dropping the HTTP or upgrade headers.
pub(super) fn rejection_headers(
    context: &ResponsesRequestContext,
    status: StatusCode,
    headers: &HeaderMap,
) -> Option<HeaderMap> {
    if context.config.profile != OpenAIResponsesProfile::ChatGptPrivate {
        return retry_headers(headers);
    }
    let delay = if status == StatusCode::TOO_MANY_REQUESTS {
        private_rate_limit_delay(headers)?
    } else {
        agentkit_http::retry_hint(headers)?
    }
    .min(Duration::from_secs(10 * 60));
    let mut normalized = HeaderMap::new();
    normalized.insert(
        "retry-after",
        HeaderValue::from_str(&delay.as_secs_f64().to_string()).ok()?,
    );
    Some(normalized)
}

fn private_rate_limit_delay(headers: &HeaderMap) -> Option<Duration> {
    headers
        .iter()
        .filter_map(|(name, value)| match name.as_str() {
            // Parse each legacy window independently so a shorter first header
            // cannot mask another, and preserve the shared Unix timestamp rules.
            "retry-after" | "ratelimit-reset" | "x-rate-limit-reset" => {
                let mut single = HeaderMap::with_capacity(1);
                single.insert(name.clone(), value.clone());
                agentkit_http::retry_hint(&single)
            }
            key if key.starts_with("x-ratelimit-reset") => {
                parse_chatgpt_reset(value.to_str().ok()?)
            }
            _ => None,
        })
        .max()
}

#[test]
fn legacy_reset_timestamps_compete_with_compound_windows_as_delays() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    for alias in ["ratelimit-reset", "x-rate-limit-reset"] {
        let mut headers = HeaderMap::new();
        headers.insert(
            alias,
            HeaderValue::from_str(&format!("{}s", now + 20)).unwrap(),
        );
        headers.insert("x-ratelimit-reset-tokens", HeaderValue::from_static("1s"));
        headers.insert("retry-after", HeaderValue::from_static("2"));
        let delay = private_rate_limit_delay(&headers).unwrap();
        assert!((Duration::from_secs(15)..=Duration::from_secs(20)).contains(&delay));
    }
}

fn parse_chatgpt_reset(value: &str) -> Option<Duration> {
    let value = value.trim();
    if let Ok(number) = value.strip_suffix('s').unwrap_or(value).parse::<f64>() {
        if !number.is_finite() || number < 0.0 {
            return None;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs_f64();
        let seconds = if number >= 1e12 {
            number / 1000.0 - now
        } else if number >= 1e9 {
            number - now
        } else {
            number
        };
        return Duration::try_from_secs_f64(seconds.max(0.0)).ok();
    }
    let mut total = Duration::ZERO;
    let mut rest = value;
    while !rest.is_empty() {
        let number_len = rest
            .find(|character: char| !character.is_ascii_digit() && character != '.')
            .filter(|length| *length > 0)?;
        let number = rest[..number_len].parse::<f64>().ok()?;
        rest = &rest[number_len..];
        let unit_len = rest
            .find(|character: char| character.is_ascii_digit() || character == '.')
            .unwrap_or(rest.len());
        let seconds = match &rest[..unit_len] {
            "h" => 3600.0,
            "m" => 60.0,
            "s" => 1.0,
            "ms" => 0.001,
            _ => return None,
        };
        total = total.saturating_add(Duration::try_from_secs_f64(number * seconds).ok()?);
        rest = &rest[unit_len..];
    }
    (!value.is_empty()).then_some(total)
}

pub(super) fn provider_error(
    reason: ProviderFailureReason,
    upstream: ProviderClassification,
) -> LoopError {
    LoopError::ProviderFailure(Box::new(ProviderFailure {
        route: ProviderRoute::Unknown,
        reason,
        last_attempt_reason: None,
        upstream,
        accounting: RetryAccounting::default(),
    }))
}

pub(super) fn local_error(reason: ProviderFailureReason) -> LoopError {
    provider_error(reason, ProviderClassification::default())
}

pub(super) fn upstream_kind(value: Option<&Value>) -> UpstreamErrorKind {
    match value.and_then(Value::as_str) {
        Some("service_unavailable_error") => UpstreamErrorKind::ServiceUnavailableError,
        Some("server_is_overloaded") => UpstreamErrorKind::ServerIsOverloaded,
        Some("server_error") => UpstreamErrorKind::ServerError,
        Some("rate_limit_error") => UpstreamErrorKind::RateLimitError,
        Some("rate_limit_exceeded") => UpstreamErrorKind::RateLimitExceeded,
        Some("temporarily_unavailable") => UpstreamErrorKind::TemporarilyUnavailable,
        Some("authentication_error") => UpstreamErrorKind::AuthenticationError,
        Some("invalid_api_key") => UpstreamErrorKind::InvalidApiKey,
        Some("invalid_authentication") => UpstreamErrorKind::InvalidAuthentication,
        Some("unauthorized") => UpstreamErrorKind::Unauthorized,
        Some("invalid_request_error") => UpstreamErrorKind::InvalidRequestError,
        Some("permission_denied") => UpstreamErrorKind::PermissionDenied,
        Some("insufficient_quota") => UpstreamErrorKind::InsufficientQuota,
        Some("content_policy_violation" | "bio_policy" | "misalignment_policy_violation") => {
            UpstreamErrorKind::ContentPolicyViolation
        }
        _ => UpstreamErrorKind::Unknown,
    }
}

// Context overflow is an allowlisted code, not a free-form type or message.
fn upstream_code(value: Option<&Value>) -> UpstreamErrorKind {
    if value.and_then(Value::as_str) == Some("context_length_exceeded") {
        UpstreamErrorKind::ContextLengthExceeded
    } else {
        upstream_kind(value)
    }
}

// Conflicting authentication/throttling/status signals do not authorize recovery.
fn context_consistent(mut classification: ProviderClassification) -> ProviderClassification {
    if classification.code == UpstreamErrorKind::ContextLengthExceeded
        && (classification
            .http_status
            .is_some_and(|status| status != 400)
            || matches!(
                classification.error_type,
                UpstreamErrorKind::AuthenticationError
                    | UpstreamErrorKind::InvalidApiKey
                    | UpstreamErrorKind::InvalidAuthentication
                    | UpstreamErrorKind::Unauthorized
                    | UpstreamErrorKind::PermissionDenied
                    | UpstreamErrorKind::RateLimitError
                    | UpstreamErrorKind::RateLimitExceeded
                    | UpstreamErrorKind::InsufficientQuota
            ))
    {
        classification.code = UpstreamErrorKind::Unknown;
    }
    classification
}

pub(super) fn http_classification(value: &Value, status: u16) -> ProviderClassification {
    let error = value.get("error").unwrap_or(&Value::Null);
    context_consistent(ProviderClassification {
        error_type: upstream_kind(error.get("type")),
        code: upstream_code(error.get("code")),
        http_status: Some(status),
    })
}

pub(super) fn stream_classification(value: &Value, kind: &str) -> ProviderClassification {
    let error = if kind == "response.failed" {
        value.pointer("/response/error").unwrap_or(&Value::Null)
    } else {
        value.get("error").unwrap_or(value)
    };
    context_consistent(ProviderClassification {
        error_type: upstream_kind(error.get("type")),
        code: upstream_code(error.get("code").or_else(|| value.get("code"))),
        http_status: error
            .get("status")
            .or_else(|| value.get("status"))
            .or_else(|| value.get("status_code"))
            .or_else(|| value.pointer("/response/status_code"))
            .and_then(Value::as_u64)
            .filter(|status| (100..=599).contains(status))
            .map(|status| status as u16),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contradictory_context_signals_do_not_authorize_recovery() {
        for value in [
            json!({"status":401,"error":{"code":"context_length_exceeded"}}),
            json!({"status":429,"error":{"code":"context_length_exceeded"}}),
            json!({"status_code":401,"error":{"code":"context_length_exceeded"}}),
            json!({"error":{"type":"authentication_error","code":"context_length_exceeded"}}),
            json!({"error":{"type":"rate_limit_error","code":"context_length_exceeded"}}),
            json!({"error":{"type":"context_length_exceeded","message":"context_length_exceeded"}}),
        ] {
            assert_ne!(
                stream_classification(&value, "error").code,
                UpstreamErrorKind::ContextLengthExceeded
            );
        }
    }

    #[test]
    fn structured_stream_errors_require_exact_context_code() {
        for kind in ["response.failed", "error"] {
            for (code, expected) in [
                ("context_length_exceeded", true),
                ("invalid_request_error", false),
                ("rate_limit_exceeded", false),
                ("invalid_api_key", false),
                ("CONTEXT_LENGTH_EXCEEDED", false),
            ] {
                let error = json!({"type":"invalid_request_error", "code":code, "message":"SECRET-PROMPT context_length_exceeded"});
                let value = if kind == "response.failed" {
                    json!({"response":{"error":error}})
                } else {
                    json!({"error":error})
                };
                let classification = stream_classification(&value, kind);
                assert_eq!(
                    classification.code == UpstreamErrorKind::ContextLengthExceeded,
                    expected
                );
                assert!(!format!("{classification:?}").contains("SECRET-PROMPT"));
            }
        }
    }

    #[test]
    fn throttling_keeps_exact_accounting_and_never_suppresses_terminal() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        let tracker = Recovery::new(
            ProviderRoute::OpenAiResponses,
            Some(Arc::new(move |event| capture.lock().unwrap().push(event))),
            usize::MAX,
            Duration::MAX,
            Duration::ZERO,
            Duration::ZERO,
        );
        for _ in 0..5 {
            tracker.started_attempt();
            tracker.completed_wait(Duration::from_millis(15));
            assert!(matches!(
                tracker.decide(Fault::new(ProviderFailureReason::Transport)),
                Action::Retry(_)
            ));
        }
        let error = tracker.finish(local_error(ProviderFailureReason::RetryBudget));
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 5);
        assert_eq!(
            error
                .provider_failure()
                .unwrap()
                .accounting
                .completed_backoff,
            Duration::from_millis(75)
        );
        tracker.succeed(); // finalization is idempotent, even across dispositions
        let events = events.lock().unwrap();
        assert!(matches!(
            events.first(),
            Some(ProviderRetryEvent::Scheduled(_))
        ));
        assert!(events.len() < 6);
        assert!(matches!(
            events.last(),
            Some(ProviderRetryEvent::Stopped(_))
        ));
    }

    #[test]
    fn unknown_classification_never_retains_payload_and_local_stops_retain_last_source() {
        let secret = "secret-customer-credential-prompt".repeat(4096);
        for value in [
            Value::Null,
            json!({"error": {"type": secret, "code": secret, "message": secret}}),
            json!({"error": {"type": 42, "code": ["secret"], "status": 900}}),
        ] {
            let classification = stream_classification(&value, "error");
            assert_eq!(classification, ProviderClassification::default());
            assert!(serde_json::to_string(&classification).unwrap().len() < 100);
        }
        let source = stream_classification(
            &json!({"response": {"error": {"type": "service_unavailable_error", "code": "server_is_overloaded"}}}),
            "response.failed",
        );
        for reason in [
            ProviderFailureReason::RetryBudget,
            ProviderFailureReason::Authentication,
            ProviderFailureReason::RetryExhausted,
        ] {
            let tracker = Recovery::new(
                ProviderRoute::OpenAiChatGptResponses,
                None,
                1,
                Duration::MAX,
                Duration::ZERO,
                Duration::ZERO,
            );
            tracker.started_attempt();
            let _ =
                tracker.decide(Fault::new(ProviderFailureReason::ResponseFailed).upstream(source));
            let error = tracker.finish(local_error(reason));
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.reason, reason);
            assert_eq!(failure.upstream, source);
            assert_eq!(
                failure.last_attempt_reason,
                Some(ProviderFailureReason::ResponseFailed)
            );
        }
    }
}
