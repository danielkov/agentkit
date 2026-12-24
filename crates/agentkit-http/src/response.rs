use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use futures_util::{FutureExt, StreamExt, stream::BoxStream};
use http::{HeaderMap, StatusCode};
use serde::de::DeserializeOwned;

use crate::HttpError;

pub type BodyStream = BoxStream<'static, Result<Bytes, HttpError>>;

pub struct HttpResponse {
    status: StatusCode,
    headers: HeaderMap,
    final_url: String,
    body: BodyStream,
}

impl std::fmt::Debug for HttpResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpResponse")
            .field("status", &self.status)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("final_url", &self.final_url)
            .field("body", &"<stream>")
            .finish()
    }
}

impl HttpResponse {
    pub fn new(
        status: StatusCode,
        headers: HeaderMap,
        final_url: String,
        body: BodyStream,
    ) -> Self {
        Self {
            status,
            headers,
            final_url,
            body,
        }
    }

    /// Apply a caller-supplied attempt deadline to the remaining body. Start
    /// timing at the send, so receiving headers or dropping a read future
    /// cannot grant the same attempt a second window.
    pub fn with_attempt_timeout(mut self, started: Instant, timeout: Duration) -> Self {
        let mut body = self.body;
        let mut expiry = Box::pin(async move {
            crate::sleep(timeout.saturating_sub(started.elapsed())).await;
        });
        let mut expired = false;
        self.body = Box::pin(futures_util::stream::poll_fn(move |cx| {
            if expired {
                return std::task::Poll::Ready(None);
            }
            if started.elapsed() >= timeout || expiry.as_mut().poll(cx).is_ready() {
                expired = true;
                return std::task::Poll::Ready(Some(Err(HttpError::Timeout {
                    operation: "HTTP request attempt",
                    timeout,
                })));
            }
            body.as_mut().poll_next(cx)
        }));
        self
    }

    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    pub fn url(&self) -> &str {
        &self.final_url
    }

    pub fn bytes_stream(self) -> BodyStream {
        self.body
    }

    fn content_length_hint(&self) -> usize {
        const MAX_PREALLOC: usize = 16 * 1024 * 1024;
        self.headers
            .get(http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.min(MAX_PREALLOC))
            .unwrap_or(0)
    }

    /// Bounds speculative `Content-Length` reservation in proportion to bytes
    /// already received so truncated or slow downloads cannot tie up large
    /// allocations before data actually arrives.
    fn bounded_capacity(hint: usize, received: usize) -> usize {
        if received == 0 {
            return 0;
        }
        hint.min(received.saturating_mul(2)).max(received)
    }

    pub async fn bytes(self) -> Result<Bytes, HttpError> {
        let hint = self.content_length_hint();
        let mut stream = self.body;
        let first = loop {
            match stream.next().await.transpose()? {
                Some(chunk) if chunk.is_empty() => continue,
                Some(chunk) => break chunk,
                None => return Ok(Bytes::new()),
            }
        };
        // Only hold `first` across a non-blocking lookahead so transports using
        // a single reusable owner-backed buffer cannot deadlock waiting for `first`
        // to drop before producing the next chunk.
        let mut second: Option<Bytes> = None;
        loop {
            match stream.next().now_or_never() {
                Some(None) => return Ok(first),
                Some(Some(Err(err))) => return Err(err),
                Some(Some(Ok(chunk))) if chunk.is_empty() => continue,
                Some(Some(Ok(chunk))) => {
                    second = Some(chunk);
                    break;
                }
                None => break,
            }
        }
        let received = first
            .len()
            .saturating_add(second.as_ref().map_or(0, Bytes::len));
        let mut buf = BytesMut::with_capacity(Self::bounded_capacity(hint, received));
        buf.extend_from_slice(&first);
        drop(first);
        if let Some(chunk) = second.take() {
            buf.extend_from_slice(&chunk);
            drop(chunk);
        }
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if !chunk.is_empty() {
                let next_len = buf.len().saturating_add(chunk.len());
                if next_len > buf.capacity() {
                    let target = Self::bounded_capacity(hint, next_len);
                    buf.reserve(target.saturating_sub(buf.len()));
                }
                buf.extend_from_slice(&chunk);
            }
            drop(chunk);
        }
        Ok(buf.freeze())
    }

    pub async fn text(self) -> Result<String, HttpError> {
        let hint = self.content_length_hint();
        let mut stream = self.body;
        let first = loop {
            match stream.next().await.transpose()? {
                Some(chunk) if chunk.is_empty() => continue,
                Some(chunk) => break chunk,
                None => return Ok(String::new()),
            }
        };
        let mut second: Option<Bytes> = None;
        loop {
            match stream.next().now_or_never() {
                Some(None) => {
                    return String::from_utf8(Vec::from(first))
                        .map_err(|e| HttpError::Body(Box::new(e)));
                }
                Some(Some(Err(err))) => return Err(err),
                Some(Some(Ok(chunk))) if chunk.is_empty() => continue,
                Some(Some(Ok(chunk))) => {
                    second = Some(chunk);
                    break;
                }
                None => break,
            }
        }
        let received = first
            .len()
            .saturating_add(second.as_ref().map_or(0, Bytes::len));
        let mut buf = Vec::with_capacity(Self::bounded_capacity(hint, received));
        buf.extend_from_slice(&first);
        drop(first);
        if let Some(chunk) = second.take() {
            buf.extend_from_slice(&chunk);
            drop(chunk);
        }
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if !chunk.is_empty() {
                let next_len = buf.len().saturating_add(chunk.len());
                if next_len > buf.capacity() {
                    let target = Self::bounded_capacity(hint, next_len);
                    buf.reserve(target.saturating_sub(buf.len()));
                }
                buf.extend_from_slice(&chunk);
            }
            drop(chunk);
        }
        String::from_utf8(buf).map_err(|e| HttpError::Body(Box::new(e)))
    }

    pub async fn json<T: DeserializeOwned>(self) -> Result<T, HttpError> {
        let bytes = self.bytes().await?;
        serde_json::from_slice(&bytes).map_err(HttpError::Deserialize)
    }

    pub fn error_for_status(self) -> Result<Self, HttpError> {
        if self.status.is_client_error() || self.status.is_server_error() {
            Err(HttpError::Other(format!(
                "response returned status {}",
                self.status
            )))
        } else {
            Ok(self)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn expired_attempt_stops_even_a_ready_body() {
        let mut body = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            String::new(),
            Box::pin(futures_util::stream::repeat_with(|| {
                Ok(Bytes::from_static(b": ping"))
            })),
        )
        .with_attempt_timeout(Instant::now(), Duration::ZERO)
        .bytes_stream();
        assert!(matches!(
            body.next().await,
            Some(Err(HttpError::Timeout { .. }))
        ));
        assert!(body.next().await.is_none());
    }

    #[tokio::test]
    async fn response_bytes_and_text_handle_empty_single_and_multi_chunk_bodies() {
        let empty = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            String::new(),
            Box::pin(futures_util::stream::empty()),
        );
        assert!(empty.bytes().await.unwrap().is_empty());

        let single = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            String::new(),
            Box::pin(futures_util::stream::once(async {
                Ok(Bytes::from_static(b"hello"))
            })),
        );
        assert_eq!(single.text().await.unwrap(), "hello");

        let mut headers = HeaderMap::new();
        headers.insert(http::header::CONTENT_LENGTH, "11".parse().unwrap());
        let multi = HttpResponse::new(
            StatusCode::OK,
            headers,
            String::new(),
            Box::pin(futures_util::stream::iter([
                Ok(Bytes::from_static(b"hello ")),
                Ok(Bytes::from_static(b"world")),
            ])),
        );
        assert_eq!(multi.text().await.unwrap(), "hello world");

        let invalid = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            String::new(),
            Box::pin(futures_util::stream::once(async {
                Ok(Bytes::from_static(&[0xff]))
            })),
        );
        assert!(matches!(invalid.text().await, Err(HttpError::Body(_))));
    }

    #[tokio::test]
    async fn response_releases_pooled_chunk_before_awaiting_next_and_bounds_prealloc() {
        use std::pin::Pin;
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Poll, Waker};
        use std::time::Duration;

        struct PoolState {
            in_use: bool,
            waker: Option<Waker>,
        }
        struct PooledChunk {
            data: &'static [u8],
            pool: Arc<Mutex<PoolState>>,
        }
        impl AsRef<[u8]> for PooledChunk {
            fn as_ref(&self) -> &[u8] {
                self.data
            }
        }
        impl Drop for PooledChunk {
            fn drop(&mut self) {
                let waker = {
                    let mut guard = self.pool.lock().unwrap();
                    guard.in_use = false;
                    guard.waker.take()
                };
                if let Some(waker) = waker {
                    waker.wake();
                }
            }
        }
        struct SingleBufferStream {
            chunks: std::collections::VecDeque<&'static [u8]>,
            pool: Arc<Mutex<PoolState>>,
        }
        impl futures_util::Stream for SingleBufferStream {
            type Item = Result<Bytes, HttpError>;
            fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                let this = self.get_mut();
                let mut guard = this.pool.lock().unwrap();
                if guard.in_use {
                    guard.waker = Some(cx.waker().clone());
                    return Poll::Pending;
                }
                let Some(data) = this.chunks.pop_front() else {
                    return Poll::Ready(None);
                };
                guard.in_use = true;
                drop(guard);
                Poll::Ready(Some(Ok(Bytes::from_owner(PooledChunk {
                    data,
                    pool: this.pool.clone(),
                }))))
            }
        }

        let make_stream = || {
            Box::pin(SingleBufferStream {
                chunks: std::collections::VecDeque::from([
                    b"hello ".as_slice(),
                    b"world".as_slice(),
                ]),
                pool: Arc::new(Mutex::new(PoolState {
                    in_use: false,
                    waker: None,
                })),
            }) as BodyStream
        };

        let resp_bytes = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            String::new(),
            make_stream(),
        );
        let bytes = tokio::time::timeout(Duration::from_secs(1), resp_bytes.bytes())
            .await
            .expect("bytes() must release pooled buffer before awaiting next chunk")
            .unwrap();
        assert_eq!(&bytes[..], b"hello world");

        let mut headers = HeaderMap::new();
        headers.insert(http::header::CONTENT_LENGTH, "16777216".parse().unwrap());
        let resp_text = HttpResponse::new(StatusCode::OK, headers, String::new(), make_stream());
        let text = tokio::time::timeout(Duration::from_secs(1), resp_text.text())
            .await
            .expect("text() must release pooled buffer before awaiting next chunk")
            .unwrap();
        assert_eq!(text, "hello world");
        assert!(text.capacity() <= 4096);
    }
}
