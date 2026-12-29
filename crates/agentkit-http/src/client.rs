use crate::{HttpRejection, RetryCause, RetryObservation};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use http::Method;

use crate::{HttpError, HttpRequest, HttpRequestBuilder, HttpResponse};

/// Send a request, return a streaming response.
///
/// Contract:
/// - [`HttpResponse::url`] must be the post-redirect URL — streamable-HTTP
///   transports resolve relative endpoints against it.
/// - The body must be surfaced as a stream, not buffered — SSE consumers
///   pull chunks incrementally.
/// - Use [`HttpError::Request`] for connect/transport failures,
///   [`HttpError::Body`] for errors that surface mid-stream.
#[async_trait]
pub trait HttpClient: Send + Sync + 'static {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError>;
}

/// Which upstream failures a resilient inference adapter may retry, whether they
/// arrive as a rejected HTTP response or as an error inside an open stream.
/// This does not enable retries on raw HTTP requests or change stream replay safety.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpRetryPolicy {
    /// Opt out: retry only what the adapter classifies as transient.
    #[default]
    Transient,
    /// Retry every upstream failure, whatever its status, type or code, within the
    /// limits of the configured [`crate::ResilienceConfig`]. Recognized context
    /// overflows and credential acquisition errors still surface. Adapters do this
    /// unless the handle selects [`HttpRetryPolicy::Transient`].
    AllRejections,
}

/// Clone-cheap handle over an [`HttpClient`]. Methods mirror `reqwest::Client`.
#[derive(Clone)]
pub struct Http {
    inner: Arc<dyn HttpClient>,
    /// `None` leaves the choice to the adapter.
    retry_policy: Option<HttpRetryPolicy>,
    observer: Option<Arc<dyn Fn(RetryObservation) + Send + Sync>>,
}

impl Http {
    pub fn new<C: HttpClient>(client: C) -> Self {
        Self::from_arc(Arc::new(client))
    }

    pub fn from_arc(inner: Arc<dyn HttpClient>) -> Self {
        Self {
            inner,
            retry_policy: None,
            observer: None,
        }
    }

    /// Observe adapter retry decisions and terminal HTTP rejections on this handle
    /// and its clones. Raw HTTP sends and credential acquisition backoffs do not
    /// emit events. A successful reactive refresh reports the original 401 as an
    /// immediate retry. The callback runs inline
    /// and may run concurrently; it should return promptly without panicking.
    pub fn with_retry_observer(
        mut self,
        observer: impl Fn(RetryObservation) + Send + Sync + 'static,
    ) -> Self {
        self.observer = Some(Arc::new(observer));
        self
    }

    /// For adapters: report the selected delay before beginning backoff.
    pub fn observe_retry(
        &self,
        started: Instant,
        retry_number: usize,
        delay: Duration,
        cause: RetryCause,
    ) {
        if let Some(observer) = &self.observer {
            observer(RetryObservation {
                cause,
                elapsed: started.elapsed(),
                retry_number: Some(retry_number),
                delay: Some(delay),
            });
        }
    }

    /// For adapters: report a rejection that will be returned to the caller.
    pub fn observe_rejection(&self, started: Instant, rejection: HttpRejection) {
        if let Some(observer) = &self.observer {
            observer(RetryObservation {
                cause: RetryCause::HttpRejection(rejection),
                elapsed: started.elapsed(),
                retry_number: None,
                delay: None,
            });
        }
    }

    /// Select the failure policy for adapters using this handle. Configure a
    /// [`crate::ResilienceConfig`] on the adapter to enable retries.
    pub fn with_retry_policy(mut self, policy: HttpRetryPolicy) -> Self {
        self.retry_policy = Some(policy);
        self
    }

    /// Whether this handle explicitly selects [`HttpRetryPolicy::AllRejections`].
    /// Adapters should use [`Self::retries_upstream_failures`].
    pub fn retries_all_rejections(&self) -> bool {
        self.retry_policy == Some(HttpRetryPolicy::AllRejections)
    }

    /// Whether a resilient adapter should ignore failure classification and retry
    /// within its limits: true unless this handle selects [`HttpRetryPolicy::Transient`].
    pub fn retries_upstream_failures(&self) -> bool {
        self.retry_policy != Some(HttpRetryPolicy::Transient)
    }

    pub fn as_arc(&self) -> &Arc<dyn HttpClient> {
        &self.inner
    }

    pub fn request(&self, method: Method, url: impl Into<String>) -> HttpRequestBuilder {
        HttpRequestBuilder::new(self.inner.clone(), method, url)
    }

    pub fn get(&self, url: impl Into<String>) -> HttpRequestBuilder {
        self.request(Method::GET, url)
    }

    pub fn post(&self, url: impl Into<String>) -> HttpRequestBuilder {
        self.request(Method::POST, url)
    }

    pub fn put(&self, url: impl Into<String>) -> HttpRequestBuilder {
        self.request(Method::PUT, url)
    }

    pub fn delete(&self, url: impl Into<String>) -> HttpRequestBuilder {
        self.request(Method::DELETE, url)
    }

    pub fn patch(&self, url: impl Into<String>) -> HttpRequestBuilder {
        self.request(Method::PATCH, url)
    }

    pub async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        self.inner.execute(request).await
    }
}

impl std::fmt::Debug for Http {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http").finish_non_exhaustive()
    }
}
