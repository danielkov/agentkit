use bytes::{Bytes, BytesMut};
use futures_util::{StreamExt, stream::BoxStream};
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
        let second = loop {
            match stream.next().await.transpose()? {
                Some(chunk) if chunk.is_empty() => continue,
                Some(chunk) => break chunk,
                None => return Ok(first),
            }
        };
        let mut buf = BytesMut::with_capacity(hint.max(first.len().saturating_add(second.len())));
        buf.extend_from_slice(&first);
        buf.extend_from_slice(&second);
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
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
        let second = loop {
            match stream.next().await.transpose()? {
                Some(chunk) if chunk.is_empty() => continue,
                Some(chunk) => break chunk,
                None => {
                    return String::from_utf8(Vec::from(first))
                        .map_err(|e| HttpError::Body(Box::new(e)));
                }
            }
        };
        let mut buf = Vec::with_capacity(hint.max(first.len().saturating_add(second.len())));
        buf.extend_from_slice(&first);
        buf.extend_from_slice(&second);
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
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
}
