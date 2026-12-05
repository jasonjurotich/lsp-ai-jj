use super::*;

pub(super) async fn do_code_action_action_resolve(
  action: &config::Action,
  transformer_backends: Arc<
    HashMap<String, Box<dyn TransformerBackend + Send + Sync>>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &CodeActionResolveRequest,
) -> anyhow::Result<CodeAction> {
  let transformer_backend =
    transformer_backends.get(&action.model).with_context(|| {
      format!(
        "model: {} not found when resolving code action",
        action.model
      )
    })?;

  let data: CodeActionResolveData = serde_json::from_value(
    request
      .params
      .data
      .clone()
      .context("the `data` field is required to resolve a code action")?,
  )
  .context(
    "the `data` field could not be deserialized when resolving the code action",
  )?;

  let params = serde_json::to_value(action.parameters.clone()).unwrap();

  // Get the prompt
  let text_document_position = TextDocumentPositionParams {
    text_document: data.text_document.clone(),
    position: data.range.start,
  };
  let (tx, rx) = oneshot::channel();
  memory_backend_tx.send(memory_worker::WorkerRequest::Prompt(
    PromptRequest::new(
      text_document_position,
      transformer_backend.get_prompt_type(&params)?,
      params.clone(),
      tx,
    ),
  ))?;
  let mut prompt = rx.await?;

  // If they have some text highlighted and we aren't doing FIM  let's get it
  if matches!(prompt, Prompt::ContextAndCode(_))
    && data.range.start != data.range.end
  {
    // Get the file
    let (tx, rx) = oneshot::channel();
    memory_backend_tx.send(memory_worker::WorkerRequest::File(
      FileRequest::new(
        TextDocumentIdentifier {
          uri: data.text_document.uri.clone(),
        },
        tx,
      ),
    ))?;
    let file_text = rx.await?;

    // Get the text
    let lines: Vec<&str> = file_text.lines().collect();
    let mut result = String::new();
    for (i, line) in lines
      .iter()
      .enumerate()
      .skip(data.range.start.line as usize)
      .take((data.range.end.line - data.range.start.line + 1) as usize)
    {
      let start_char = if i == data.range.start.line as usize {
        data.range.start.character as usize
      } else {
        0
      };
      let end_char = if i == data.range.end.line as usize {
        data.range.end.character as usize + 1
      } else {
        line.len()
      };

      if start_char < line.len() {
        result.push_str(&line[start_char..end_char.min(line.len())]);
      }

      if i != data.range.end.line as usize {
        result.push('\n');
      }
    }

    // Update our prompt to include the selected text
    if let Prompt::ContextAndCode(prompt) = &mut prompt {
      prompt.selected_text = Some(result)
    }
  }

  // Get the response
  let mut response = transformer_backend.do_completion(&prompt, params).await?;
  response.insert_text =
    post_process_response(response.insert_text, &prompt, &action.post_process);

  let edit = TextEdit::new(
    Range::new(
      Position::new(data.range.start.line, data.range.start.character),
      Position::new(data.range.end.line, data.range.end.character),
    ),
    response.insert_text.clone(),
  );

  #[expect(
    clippy::mutable_key_type,
    reason = "lsp_types::WorkspaceEdit keys its changes by Uri"
  )]
  let changes = HashMap::from([(data.text_document.uri, vec![edit])]);

  Ok(CodeAction {
    title: action.action_display_name.clone(),
    edit: Some(WorkspaceEdit {
      changes: Some(changes),
      ..Default::default()
    }),
    ..Default::default()
  })
}

// TODO: @silas we need to make this compatible with any llm backend
pub(super) async fn do_code_action_resolve(
  transformer_backends: Arc<
    HashMap<String, Box<dyn TransformerBackend + Send + Sync>>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &CodeActionResolveRequest,
  config: &Config,
) -> anyhow::Result<Response> {
  let action =
    if let Some(chat_action) = config.get_chats().iter().find(|chat_action| {
      chat_action.action_display_name == request.params.title
    }) {
      do_chat_code_action_resolve(
        chat_action,
        transformer_backends,
        memory_backend_tx,
        request,
        config,
      )
      .await?
    } else {
      let action = config
        .get_actions()
        .iter()
        .find(|action| action.action_display_name == request.params.title)
        .with_context(|| {
          format!(
            "action: {} does not exist in `chats` or `actions`",
            request.params.title
          )
        })?;
      do_code_action_action_resolve(
        action,
        transformer_backends,
        memory_backend_tx,
        request,
      )
      .await?
    };
  Ok(Response {
    id: request.id.clone(),
    result: Some(serde_json::to_value(action).unwrap()),
    error: None,
  })
}

pub(super) async fn do_code_action_request(
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &CodeActionRequest,
  config: &Config,
) -> anyhow::Result<Response> {
  let actions = config.get_actions();
  let chats = config.get_chats();

  let enabled_chats =
    futures::future::join_all(chats.iter().map(|chat| async {
      let (tx, rx) = oneshot::channel();
      memory_backend_tx.clone().send(
        memory_worker::WorkerRequest::CodeActionRequest(
          memory_worker::CodeActionRequest::new(
            request.params.text_document.clone(),
            request.params.range,
            chat.trigger.clone(),
            tx,
          ),
        ),
      )?;
      anyhow::Ok(rx.await?)
    }))
    .await
    .into_iter()
    .collect::<anyhow::Result<Vec<bool>>>()?;

  let mut code_actions: Vec<CodeAction> = chats
    .iter()
    .zip(enabled_chats)
    .filter(|(_, is_enabled)| *is_enabled)
    .map(|(chat, _)| CodeAction {
      title: chat.action_display_name.to_owned(),
      data: Some(
        serde_json::to_value(CodeActionResolveData {
          text_document: request.params.text_document.clone(),
          range: request.params.range,
        })
        .unwrap(),
      ),
      ..Default::default()
    })
    .collect();

  code_actions.extend(actions.iter().map(|action| {
    CodeAction {
      title: action.action_display_name.to_owned(),
      data: Some(
        serde_json::to_value(CodeActionResolveData {
          text_document: request.params.text_document.clone(),
          range: request.params.range,
        })
        .unwrap(),
      ),
      ..Default::default()
    }
  }));

  Ok(Response {
    id: request.id.clone(),
    result: Some(serde_json::to_value(&code_actions).unwrap()),
    error: None,
  })
}
