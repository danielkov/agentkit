use std::error::Error as StdError;
use std::time::Duration;

use thiserror::Error;

pub type BoxError = Box<dyn StdError + Send + Sync>;

#[derive(Debug, Error)]
pub enum HttpError {
    #[error("invalid URL: {0}")]
    InvalidUrl(String),

    #[error("invalid header: {0}")]
    InvalidHeader(String),

    #[error("request body serialization failed: {0}")]
    Serialize(#[source] serde_json::Error),

    #[error("response body deserialization failed: {0}")]
    Deserialize(#[source] serde_json::Error),

    #[error("request failed: {0}")]
    Request(#[source] BoxError),

    #[error("response body read failed: {0}")]
    Body(#[source] BoxError),

    #[error("{operation} timed out after {timeout:?}")]
    Timeout {
        operation: &'static str,
        timeout: Duration,
    },

    #[error("response body was truncated (expected {expected} bytes, received {received})")]
    TruncatedBody { expected: u64, received: u64 },

    #[error("{0}")]
    Other(String),
}

impl HttpError {
    pub fn request<E>(err: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self::Request(Box::new(err))
    }

    pub fn body<E>(err: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self::Body(Box::new(err))
    }

    /// Whether the request could not be built, so nothing was ever sent.
    pub fn is_unsendable(&self) -> bool {
        match self {
            Self::InvalidUrl(_) | Self::InvalidHeader(_) | Self::Serialize(_) => true,
            #[cfg(any(feature = "reqwest-client", feature = "reqwest-middleware-client"))]
            Self::Request(source) => {
                if let Some(error) = source.downcast_ref::<reqwest::Error>() {
                    return error.is_builder();
                }
                #[cfg(feature = "reqwest-middleware-client")]
                if let Some(error) = source.downcast_ref::<reqwest_middleware::Error>() {
                    return error.is_builder();
                }
                false
            }
            _ => false,
        }
    }

    /// Whether the failure is transient at the HTTP transport layer.
    /// The adapter still decides whether replaying its request is safe.
    pub fn is_retryable_transport(&self) -> bool {
        match self {
            Self::Request(source) => {
                #[cfg(any(feature = "reqwest-client", feature = "reqwest-middleware-client"))]
                if let Some(error) = source.downcast_ref::<reqwest::Error>() {
                    return !error.is_builder() && !error.is_redirect();
                }
                #[cfg(feature = "reqwest-middleware-client")]
                if let Some(error) = source.downcast_ref::<reqwest_middleware::Error>() {
                    return !error.is_builder() && !error.is_redirect();
                }
                !source.is::<std::str::Utf8Error>()
            }
            Self::Body(source) => {
                !source.is::<std::string::FromUtf8Error>() && !source.is::<std::str::Utf8Error>()
            }
            Self::Timeout { .. } | Self::TruncatedBody { .. } => true,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_errors_are_terminal_but_body_disconnects_are_transient() {
        let bad = String::from_utf8(vec![0xff]).unwrap_err();
        assert!(!HttpError::body(bad.utf8_error()).is_retryable_transport());
        assert!(!HttpError::body(bad).is_retryable_transport());
        assert!(
            HttpError::body(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
                .is_retryable_transport()
        );
    }

    #[cfg(any(feature = "reqwest-client", feature = "reqwest-middleware-client"))]
    #[tokio::test]
    async fn invalid_endpoint_does_not_trigger_retries() {
        async fn check(client: &dyn crate::HttpClient) {
            let request = crate::HttpRequest::new(http::Method::GET, "relative");
            let error = client.execute(request).await.err().unwrap();
            assert!(!error.is_retryable_transport());
        }
        #[cfg(feature = "reqwest-client")]
        check(&reqwest::Client::new()).await;
        #[cfg(feature = "reqwest-middleware-client")]
        check(&reqwest_middleware::ClientBuilder::new(reqwest::Client::new()).build()).await;
    }
}
