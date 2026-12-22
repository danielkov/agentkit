use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_adapter_completions::{CompletionsAdapter, CompletionsProvider};
use agentkit_core::{FinishReason, Item, ItemKind, Part, ToolOutput};
use agentkit_http::{
    Bytes, HeaderMap, Http, HttpClient, HttpError, HttpRequest, HttpResponse, StatusCode,
};
use agentkit_loop::{
    Agent, InferenceRecoveryPolicy, LoopError, LoopInterrupt, LoopStep, SessionConfig, TurnRequest,
};
use agentkit_tools_core::ToolRegistry;
use async_trait::async_trait;
use futures_util::stream;
use serde_json::{Value, json};

use crate::{mock_tool::StaticTool, start_with_initial_input};

#[derive(Clone)]
struct Provider {
    config: Value,
    turns: Arc<Mutex<Vec<TurnRequest>>>,
}

impl CompletionsProvider for Provider {
    type Config = Value;

    fn provider_name(&self) -> &str {
        "test"
    }
    fn endpoint_url(&self) -> &str {
        "https://example.test/chat/completions"
    }
    fn config(&self) -> &Value {
        &self.config
    }

    // Capture the loop's turn ID and transcript before wire serialization loses IDs.
    fn prompt_cache_plan(
        &self,
        request: &TurnRequest,
    ) -> Result<agentkit_adapter_completions::CompletionsPromptCachePlan, LoopError> {
        self.turns.lock().unwrap().push(request.clone());
        Ok(agentkit_adapter_completions::CompletionsPromptCachePlan::default())
    }
}

#[derive(Default)]
struct PostToolEof(Mutex<Vec<Value>>);

#[async_trait]
impl HttpClient for PostToolEof {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let mut requests = self.0.lock().unwrap();
        requests.push(serde_json::from_slice(&request.body.unwrap()).unwrap());
        let event = |delta: Value, finish: Option<&str>| {
            let data = json!({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            format!("data: {data}\n\n")
        };
        let body = match requests.len() {
            1 => {
                event(
                    json!({"tool_calls": [{
                        "index": 0, "id": "committed", "type": "function",
                        "function": {"name": "increment", "arguments": "{}"}
                    }]}),
                    None,
                ) + &event(json!({}), Some("tool_calls"))
                    + "data: [DONE]\n\n"
            }
            // Clean EOF without a finish reason or [DONE].
            2 => event(json!({"content": "partial"}), None),
            3 => {
                event(json!({"content": "done"}), None)
                    + &event(json!({}), Some("stop"))
                    + "data: [DONE]\n\n"
            }
            _ => panic!("unexpected extra request"),
        };
        Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            request.url,
            Box::pin(stream::iter([Ok(Bytes::from(body))])),
        ))
    }
}

#[tokio::test]
async fn loop_retries_post_tool_eof_with_exact_committed_history() {
    let turns = Arc::new(Mutex::new(Vec::new()));
    let transport = Arc::new(PostToolEof::default());
    let model = CompletionsAdapter::with_client(
        Provider {
            config: json!({"model": "test"}),
            turns: turns.clone(),
        },
        Http::from_arc(transport.clone()),
    );
    let tool = StaticTool::new("increment", "Increment counter", ToolOutput::text("1"));
    let agent = Agent::builder()
        .model(model)
        .inference_recovery(InferenceRecoveryPolicy::unbounded())
        .add_tool_source(ToolRegistry::new().with(tool.clone()))
        .build()
        .unwrap();
    let mut driver = start_with_initial_input(
        agent,
        SessionConfig::new("post-tool").with_response_attempt_supersession(),
        vec![Item::text(ItemKind::User, "increment once")],
    )
    .await;
    assert!(matches!(
        driver.next().await.unwrap(),
        LoopStep::Interrupt(LoopInterrupt::AfterToolResult(_))
    ));
    let committed = driver.snapshot().transcript;
    let step = tokio::time::timeout(Duration::from_secs(5), driver.next())
        .await
        .expect("recovery timed out")
        .unwrap();
    let LoopStep::Finished(result) = step else {
        panic!("expected completion after one tool round")
    };
    assert_eq!(result.finish_reason, FinishReason::Completed);
    assert_eq!(tool.call_count(), 1);
    assert_eq!(tool.invocations()[0].call_id.as_str(), "committed");

    let turns = turns.lock().unwrap();
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[1].transcript, committed);
    assert_eq!(turns[1], turns[2]);
    let requests = transport.0.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1], requests[2]);
    let messages = requests[1]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["tool_calls"][0]["id"], "committed");
    assert_eq!(messages[2]["tool_call_id"], "committed");
    assert_eq!(messages[2]["content"], "1");
    let transcript = driver.snapshot().transcript;
    assert_eq!(transcript.len(), committed.len() + 1);
    assert!(
        matches!(&transcript.last().unwrap().parts[..], [Part::Text(text)] if text.text == "done")
    );
}
