use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_adapter_completions::{CompletionsAdapter, CompletionsProvider};
use agentkit_core::{Delta, FinishReason, Item, ItemKind, Part, ToolOutput};
use agentkit_http::{
    Bytes, HeaderMap, Http, HttpClient, HttpError, HttpRequest, HttpResponse, ResilienceConfig,
    StatusCode,
};
use agentkit_integration_tests::{mock_tool::RecordingTool, start_with_initial_input};
use agentkit_loop::{
    Agent, AgentEvent, LoopInterrupt, LoopObserver, LoopStep, ObservedEvent, SessionConfig,
};
use agentkit_tools_core::{ToolName, ToolRegistry, ToolSpec};
use async_trait::async_trait;
use futures_util::stream;
use serde_json::{Value, json};

#[derive(Clone)]
struct Provider(Value);

impl CompletionsProvider for Provider {
    type Config = Value;

    fn provider_name(&self) -> &str {
        "test"
    }
    fn endpoint_url(&self) -> &str {
        "https://example.test/chat/completions"
    }
    fn config(&self) -> &Value {
        &self.0
    }
}

#[derive(Default)]
struct DisconnectOnce {
    requests: Mutex<Vec<Value>>,
}

fn delta(value: Value) -> Bytes {
    let event = json!({"choices": [{"index": 0, "delta": value}]});
    format!("data: {event}\n\n").into()
}

fn finish(reason: &str) -> Bytes {
    let event = json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]});
    format!("data: {event}\n\ndata: [DONE]\n\n").into()
}

#[async_trait]
impl HttpClient for DisconnectOnce {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let mut requests = self.requests.lock().unwrap();
        requests.push(serde_json::from_slice(&request.body.unwrap()).unwrap());
        let call = |id: &str| {
            delta(json!({"tool_calls": [{
                "index": 0, "id": id, "type": "function",
                "function": {"name": "increment", "arguments": "{}"}
            }]}))
        };
        let chunks = match requests.len() {
            // Even complete-looking arguments must have no effect before the stream commits.
            1 => vec![
                Ok(delta(json!({"content": "stale text"}))),
                Ok(call("stale-call")),
                Err(HttpError::body(std::io::Error::other("disconnected"))),
            ],
            2 => vec![Ok(call("replacement")), Ok(finish("tool_calls"))],
            3 => vec![Ok(delta(json!({"content": "done"}))), Ok(finish("stop"))],
            _ => panic!("unexpected extra request"),
        };
        Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            request.url,
            Box::pin(stream::iter(chunks)),
        ))
    }
}

#[derive(Clone, Default)]
struct Events(Arc<Mutex<Vec<String>>>);

impl LoopObserver for Events {
    fn handle_event(&self, event: &ObservedEvent) {
        let label = match &event.event {
            AgentEvent::TurnStarted { .. } => "start".into(),
            AgentEvent::ContentDelta(Delta::AppendText { chunk, .. }) => chunk.clone(),
            AgentEvent::ResponseAttemptSuperseded => "superseded".into(),
            AgentEvent::ToolExecutionStarted(call) => call.id.as_str().to_owned(),
            AgentEvent::TurnFinished(_) => "finish".into(),
            _ => return,
        };
        self.0.lock().unwrap().push(label);
    }
}

#[tokio::test]
async fn disconnected_completion_replays_within_one_turn_and_commits_one_effect() {
    let transport = Arc::new(DisconnectOnce::default());
    let model = CompletionsAdapter::with_client(
        Provider(json!({"model": "test"})),
        Http::from_arc(transport.clone()),
    )
    .with_resilience(ResilienceConfig {
        initial_backoff: Duration::ZERO,
        ..ResilienceConfig::unbounded()
    });
    let counter = Arc::new(Mutex::new(0));
    let value = counter.clone();
    let increment = RecordingTool::new(
        ToolSpec::new(
            ToolName::new("increment"),
            "Increment counter",
            json!({"type":"object"}),
        ),
        move |_| {
            let mut value = value.lock().unwrap();
            *value += 1;
            Ok(ToolOutput::text(value.to_string()))
        },
    );
    let events = Events::default();
    let agent = Agent::builder()
        .model(model)
        .observer(events.clone())
        .add_tool_source(ToolRegistry::new().with(increment))
        .build()
        .unwrap();
    let mut driver = start_with_initial_input(
        agent,
        SessionConfig::new("disconnect").with_response_attempt_supersession(),
        vec![Item::text(ItemKind::User, "increment once")],
    )
    .await;
    let result = tokio::time::timeout(Duration::from_secs(5), async {
        assert!(matches!(
            driver.next().await.unwrap(),
            LoopStep::Interrupt(LoopInterrupt::AfterToolResult(_))
        ));
        let LoopStep::Finished(result) = driver.next().await.unwrap() else {
            panic!("expected turn completion after a single tool round");
        };
        result
    })
    .await
    .expect("recovery timed out");

    assert_eq!(result.finish_reason, FinishReason::Completed);
    assert_eq!(*counter.lock().unwrap(), 1);
    assert_eq!(
        *events.0.lock().unwrap(),
        [
            "start",
            "stale text",
            "{}",
            "superseded",
            "{}",
            "replacement",
            "done",
            "finish"
        ]
    );
    let requests = transport.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0], requests[1]);
    let messages = requests[2]["messages"].as_array().unwrap();
    assert_eq!(messages.last().unwrap()["tool_call_id"], "replacement");
    let transcript = driver.snapshot().transcript;
    assert_eq!(
        transcript.iter().map(|item| &item.kind).collect::<Vec<_>>(),
        [
            &ItemKind::User,
            &ItemKind::Assistant,
            &ItemKind::Tool,
            &ItemKind::Assistant
        ]
    );
    assert!(matches!(&transcript[3].parts[..], [Part::Text(text)] if text.text == "done"));
    assert!(
        !serde_json::to_string(&(messages, transcript, result.items))
            .unwrap()
            .contains("stale")
    );
}
