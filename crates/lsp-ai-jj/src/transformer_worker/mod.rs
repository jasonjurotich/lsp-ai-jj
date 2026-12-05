use anyhow::{Context, Result, anyhow};
use lsp_server::{Connection, Message, RequestId, Response};
use lsp_types::{
  CodeAction, CodeActionParams, CompletionItem, CompletionItemKind,
  CompletionList, CompletionParams, CompletionResponse, Position, Range,
  TextDocumentIdentifier, TextDocumentPositionParams, TextEdit, WorkspaceEdit,
};
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;
use std::{
  collections::HashMap,
  sync::{Arc, mpsc::RecvTimeoutError},
  time::{Duration, SystemTime},
};
use tokio::sync::oneshot;
use tracing::{error, info, instrument, warn};

use crate::transformer_backends::gemini::{GeminiContent, Part};
use serde_json::Value;

use crate::config::{self, ChatMessage, Config};
use crate::custom_requests::generation::{GenerateResult, GenerationParams};
use crate::custom_requests::generation_stream::GenerationStreamParams;
use crate::memory_backends::Prompt;
use crate::memory_worker::{self, FileRequest, FilterRequest, PromptRequest};
use crate::transformer_backends::TransformerBackend;
use crate::utils::{TOKIO_RUNTIME, ToResponseError};

static RE: LazyLock<Mutex<HashMap<String, Regex>>> =
  LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Clone, Debug)]
pub(crate) struct CompletionRequest {
  id: RequestId,
  params: CompletionParams,
}

impl CompletionRequest {
  pub(crate) fn new(id: RequestId, params: CompletionParams) -> Self {
    Self { id, params }
  }
}

#[derive(Clone, Debug)]
pub(crate) struct GenerationRequest {
  id: RequestId,
  params: GenerationParams,
}

impl GenerationRequest {
  pub(crate) fn new(id: RequestId, params: GenerationParams) -> Self {
    Self { id, params }
  }
}

// The generate stream is not yet ready but we don't want to remove it
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct GenerationStreamRequest {
  id: RequestId,
  params: GenerationStreamParams,
}

impl GenerationStreamRequest {
  pub(crate) fn new(id: RequestId, params: GenerationStreamParams) -> Self {
    Self { id, params }
  }
}

#[derive(Clone, Debug)]
pub(crate) struct CodeActionRequest {
  id: RequestId,
  params: CodeActionParams,
}

impl CodeActionRequest {
  pub(crate) fn new(id: RequestId, params: CodeActionParams) -> Self {
    Self { id, params }
  }
}

#[derive(Clone, Debug)]
pub(crate) struct CodeActionResolveRequest {
  id: RequestId,
  params: CodeAction,
}

impl CodeActionResolveRequest {
  pub(crate) fn new(id: RequestId, params: CodeAction) -> Self {
    Self { id, params }
  }
}

#[derive(Clone, Debug)]
pub(crate) enum WorkerRequest {
  Shutdown,
  Completion(CompletionRequest),
  Generation(GenerationRequest),
  GenerationStream(GenerationStreamRequest),
  CodeActionRequest(CodeActionRequest),
  CodeActionResolveRequest(CodeActionResolveRequest),
}

impl WorkerRequest {
  fn get_id(&self) -> RequestId {
    match self {
      WorkerRequest::Shutdown => unreachable!(),
      WorkerRequest::Completion(r) => r.id.clone(),
      WorkerRequest::Generation(r) => r.id.clone(),
      WorkerRequest::GenerationStream(r) => r.id.clone(),
      WorkerRequest::CodeActionRequest(r) => r.id.clone(),
      WorkerRequest::CodeActionResolveRequest(r) => r.id.clone(),
    }
  }
}

pub(crate) struct DoCompletionResponse {
  pub(crate) insert_text: String,
}

pub(crate) struct DoGenerationResponse {
  pub(crate) generated_text: String,
}

#[allow(dead_code)]
pub(crate) struct DoGenerationStreamResponse {
  pub(crate) generated_text: String,
}

pub(crate) fn run(
  transformer_backends: HashMap<
    String,
    Box<dyn TransformerBackend + Send + Sync>,
  >,
  memory_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  transformer_rx: std::sync::mpsc::Receiver<WorkerRequest>,
  connection: Arc<Connection>,
  config: Config,
) {
  if let Err(e) = do_run(
    transformer_backends,
    memory_tx,
    transformer_rx,
    connection,
    config,
  ) {
    error!("error in transformer worker: {e:?}")
  }
}

fn do_run(
  transformer_backends: HashMap<
    String,
    Box<dyn TransformerBackend + Send + Sync>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  transformer_rx: std::sync::mpsc::Receiver<WorkerRequest>,
  connection: Arc<Connection>,
  config: Config,
) -> anyhow::Result<()> {
  let transformer_backends = Arc::new(transformer_backends);

  // If this errors completion is disabled
  let max_requests_per_second =
    config.get_completion_transformer_max_requests_per_second();
  let mut last_completion_request_time = SystemTime::now();
  let mut last_completion_request = None;

  let run_dispatch_request = |request| {
    let task_connection = connection.clone();
    let task_transformer_backends = transformer_backends.clone();
    let task_memory_backend_tx = memory_backend_tx.clone();
    let task_config = config.clone();
    TOKIO_RUNTIME.spawn(async move {
      dispatch_request(
        request,
        task_connection,
        task_transformer_backends,
        task_memory_backend_tx,
        task_config,
      )
      .await;
    });
  };

  loop {
    // We want to rate limit completions without dropping the last rate limited request
    let request = transformer_rx.recv_timeout(Duration::from_millis(5));

    match request {
      Ok(request) => match &request {
        WorkerRequest::Shutdown => {
          return Ok(());
        }
        WorkerRequest::Completion(completion_request) => {
          if max_requests_per_second.is_ok() {
            last_completion_request = Some(request);
          } else {
            // If completion is disabled return an empty response
            let completion_list = CompletionList {
              is_incomplete: false,
              items: vec![],
            };
            let result = Some(CompletionResponse::List(completion_list));
            let result = serde_json::to_value(result).unwrap();
            if let Err(e) =
              connection.sender.send(Message::Response(Response {
                id: completion_request.id.clone(),
                result: Some(result),
                error: None,
              }))
            {
              error!("sending empty response for completion request: {e:?}");
            }
          }
        }
        _ => run_dispatch_request(request),
      },
      Err(RecvTimeoutError::Disconnected) => {
        anyhow::bail!("channel disconnected")
      }
      _ => {}
    }

    if let Ok(max_requests_per_second) = max_requests_per_second {
      if SystemTime::now()
        .duration_since(last_completion_request_time)?
        .as_secs_f32()
        < 1. / max_requests_per_second
      {
        continue;
      }

      if let Some(request) = last_completion_request.take() {
        last_completion_request_time = SystemTime::now();
        run_dispatch_request(request);
      }
    }
  }
}

#[instrument(skip(
  connection,
  transformer_backends,
  memory_backend_tx,
  config
))]
async fn dispatch_request(
  request: WorkerRequest,
  connection: Arc<Connection>,
  transformer_backends: Arc<
    HashMap<String, Box<dyn TransformerBackend + Send + Sync>>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  config: Config,
) {
  info!(
    "dispatch_request: Received request (id: {:?}).",
    request.get_id()
  );
  let response = match generate_response(
    request.clone(),
    transformer_backends,
    memory_backend_tx,
    config,
  )
  .await
  {
    Ok(response) => {
      info!(
        "dispatch_request: generate_response returned Ok (id: {:?}).",
        response.id
      );

      response
    }
    Err(e) => {
      error!("generating response: {e:?}");
      Response {
        id: request.get_id(),
        result: None,
        error: Some(e.to_response_error(-32603)),
      }
    }
  };

  info!(
    "dispatch_request: Attempting to send final response (id: {:?}) back to main thread.",
    response.id
  );
  if let Err(e) = connection.sender.send(Message::Response(response)) {
    error!("sending response: {e:?}");
  }
  info!(
    "dispatch_request: Finished processing request (id: {:?}).",
    request.get_id()
  ); // Use original request id
}

async fn generate_response(
  request: WorkerRequest,
  transformer_backends: Arc<
    HashMap<String, Box<dyn TransformerBackend + Send + Sync>>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  config: Config,
) -> anyhow::Result<Response> {
  match request {
    WorkerRequest::Completion(request) => {
      let completion_config = config
        .config
        .completion
        .as_ref()
        .context("Completions is none")?;
      let transformer_backend = transformer_backends
        .get(&completion_config.model)
        .with_context(|| {
          format!("can't find model: {}", completion_config.model)
        })?;
      do_completion(
        transformer_backend.as_ref(),
        memory_backend_tx,
        &request,
        &config,
      )
      .await
    }
    WorkerRequest::Generation(request) => {
      info!(
        "generate_response: Handling Generation request (id: {:?}) for model '{}'",
        request.id, request.params.model
      );
      let transformer_backend = transformer_backends
        .get(&request.params.model)
        .with_context(|| {
          format!("can't find model: {}", request.params.model)
        })?;
      info!(
        "generate_response: Found backend for model '{}'. Calling helper do_generate.",
        request.params.model
      );
      do_generate(
        transformer_backend.as_ref(),
        memory_backend_tx,
        &request,
        &config,
      )
      .await
      .with_context(|| {
        format!("helper do_generate failed for id {:?}", request.id)
      }) // Add context here
    }
    WorkerRequest::GenerationStream(_) => {
      anyhow::bail!("Streaming is not yet supported")
    }
    WorkerRequest::CodeActionRequest(request) => {
      info!(
        "generate_response: Handling CodeActionResolveRequest (id: {:?})",
        request.id
      );
      do_code_action_request(memory_backend_tx, &request, &config)
        .await
        .with_context(|| {
          format!("do_code_action_resolve failed for id {:?}", request.id)
        })
    }
    WorkerRequest::CodeActionResolveRequest(request) => {
      do_code_action_resolve(
        transformer_backends,
        memory_backend_tx,
        &request,
        &config,
      )
      .await
    }
    WorkerRequest::Shutdown => unreachable!(),
  }
}

#[derive(Debug, Deserialize, Serialize)]
struct CodeActionResolveData {
  text_document: TextDocumentIdentifier,
  range: Range,
}

mod chat_action;
mod code_action;
mod generate;
mod post_process;
#[cfg(test)]
mod tests;

use chat_action::*;
use code_action::*;
use generate::*;
use post_process::*;
