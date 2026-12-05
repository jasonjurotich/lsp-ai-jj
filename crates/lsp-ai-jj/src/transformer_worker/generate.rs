use super::*;

pub(super) async fn do_completion(
  transformer_backend: &Box<dyn TransformerBackend + Send + Sync>,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &CompletionRequest,
  config: &Config,
) -> anyhow::Result<Response> {
  let params = serde_json::to_value(
    config
      .config
      .completion
      .as_ref()
      .context("Completions is None")?
      .parameters
      .clone(),
  )
  .unwrap();

  // Build the prompt
  let (tx, rx) = oneshot::channel();
  memory_backend_tx.send(memory_worker::WorkerRequest::Prompt(
    PromptRequest::new(
      request.params.text_document_position.clone(),
      transformer_backend.get_prompt_type(&params)?,
      params.clone(),
      tx,
    ),
  ))?;
  let prompt = rx.await?;

  // Get the filter text
  let (tx, rx) = oneshot::channel();
  memory_backend_tx.send(memory_worker::WorkerRequest::FilterText(
    FilterRequest::new(request.params.text_document_position.clone(), tx),
  ))?;
  let filter_text = rx.await?;

  // Get the response
  let mut response = transformer_backend.do_completion(&prompt, params).await?;

  if let Some(post_process) = config.get_completions_post_process() {
    response.insert_text =
      post_process_response(response.insert_text, &prompt, post_process);
  }

  // Build and send the response
  let completion_text_edit = TextEdit::new(
    Range::new(
      Position::new(
        request.params.text_document_position.position.line,
        request.params.text_document_position.position.character,
      ),
      Position::new(
        request.params.text_document_position.position.line,
        request.params.text_document_position.position.character,
      ),
    ),
    response.insert_text.clone(),
  );
  let item = CompletionItem {
    label: format!("ai - {}", response.insert_text),
    filter_text: Some(filter_text),
    text_edit: Some(lsp_types::CompletionTextEdit::Edit(completion_text_edit)),
    kind: Some(CompletionItemKind::TEXT),
    ..Default::default()
  };
  let completion_list = CompletionList {
    is_incomplete: false,
    items: vec![item],
  };
  let result = Some(CompletionResponse::List(completion_list));
  let result = serde_json::to_value(result).unwrap();
  Ok(Response {
    id: request.id.clone(),
    result: Some(result),
    error: None,
  })
}

pub(super) async fn do_generate(
  transformer_backend: &Box<dyn TransformerBackend + Send + Sync>,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &GenerationRequest,
  app_config: &Config,
) -> anyhow::Result<Response> {
  info!("Starting do_generate for model: {}", request.params.model);
  // This line below (the let params) takes the parameters that were loaded from your TOML configuration (the [language-server.lsp-ai.config.chat.parameters] section) which are stored inside the incoming request object.
  // It converts them into a serde_json::Value. At this point, params contains your correctly structured systemInstruction and generationConfig, but nothing else.

  let mut params = serde_json::to_value(request.params.parameters.clone())
    .context("Failed to serialize request parameters to JSON Value")?;
  info!(
    "Initial params from config: {}",
    serde_json::to_string_pretty(&params).unwrap_or_default()
  );

  let (tx, rx) = oneshot::channel();
  info!("do_generate: Sending Prompt request to memory worker.");
  memory_backend_tx.send(memory_worker::WorkerRequest::Prompt(
    PromptRequest::new(
      request.params.text_document_position.clone(),
      transformer_backend.get_prompt_type(&params)?,
      params.clone(),
      tx,
    ),
  ))?;

  let prompt = rx
    .await
    .context("Failed to receive prompt from memory worker")?;
  info!("Prompt built successfully by memory worker.");

  // ________________________________________________________________________
  // First new part added for new code for gemini
  let history_text = match &prompt {
    Prompt::ContextAndCode(ctx_code_prompt) => {
      info!(
        "do_generate: Extracting history from prompt.code (length {}).",
        ctx_code_prompt.code.len()
      ); // Check if .code actually contains tags, otherwise maybe history is empty?
      if ctx_code_prompt.code.contains("<|user|>")
        || ctx_code_prompt.code.contains("<|assistant|>")
      {
        &ctx_code_prompt.code
      } else {
        warn!(
          "Prompt.code does not seem to contain history tags. Proceeding with empty history."
        );
        "" // Treat as empty history if no tags found
      }
    }
    Prompt::FIM(_) => {
      warn!("do_generate called with FIM prompt, history processing skipped.");
      "" // No history relevant for FIM
    }
  };

  info!("do_generate: Calling parse_history_text_to_chat_messages.");
  let mut chat_history = parse_history_text_to_chat_messages(history_text);
  info!("Parsed {} messages from history text.", chat_history.len());

  // let mut chat_history: Vec<ChatMessage> = Vec::new();
  // info!("Temporarily bypassing history parser, empty history for testing.");

  // _____________________________________________________________________________
  // Second new part added for gemini

  // --- Step 5: Check if the backend is Gemini ---
  let model_name = &request.params.model;
  let model_config_option = app_config.config.models.get(model_name);
  let is_gemini =
    matches!(model_config_option, Some(config::ValidModel::Gemini(_)));

  // --- Step 6: Modify 'params' based on the backend type ---
  // Ensure 'params' is a mutable JSON object map
  info!("do_generate: Modifying params based on backend type.");
  if let Some(params_map) = params.as_object_mut() {
    if is_gemini {
      info!(
        "Model '{}' is Gemini type. Preparing 'contents'.",
        model_name
      );
      // Remove potentially conflicting "messages" key if present from initial params
      params_map.remove("messages");

      // Convert Vec<ChatMessage> to Vec<GeminiContent>
      let gemini_contents: Vec<GeminiContent> = chat_history // Use the parsed history
        .into_iter() // Use into_iter if Vec is owned, or iter() if reference
        .map(|msg| {
          GeminiContent::new(
            msg.role, // Assumes ChatMessage fields match
            vec![Part { text: msg.content }],
          )
        })
        .collect();

      info!(
        "do_generate: Converted {} messages to GeminiContent.",
        gemini_contents.len()
      );

      // Serialize and insert "contents"
      match serde_json::to_value(gemini_contents) {
        Ok(contents_value) => {
          params_map.insert("contents".to_string(), contents_value);
          info!("Inserted 'contents' key into params JSON object.");
        }
        Err(e) => {
          error!(
            "Failed to serialize Vec<GeminiContent> to JSON Value: {}",
            e
          );
          return Err(anyhow!("Failed to serialize Gemini contents: {}", e));
        }
      }
    } else {
      // For Anthropic and potentially others
      info!(
        "Model '{}' is not Gemini type. Preparing 'messages'.",
        model_name
      );
      // Remove potentially conflicting "contents" key if present
      params_map.remove("contents");

      // Filter out empty messages AFTER parsing (the parser should ideally handle this, but double-check)
      // Anthropic specifically failed with an empty assistant message in the middle.
      // The parser above should avoid creating empty messages if trim().is_empty() checks work.
      // Let's keep a check just in case the parser implementation changes.
      let original_len = chat_history.len();
      chat_history.retain(|msg| !msg.content.is_empty());
      if chat_history.len() < original_len {
        warn!(
          "Filtered out {} potentially empty messages for non-Gemini backend.",
          original_len - chat_history.len()
        );
      }

      // Serialize Vec<ChatMessage> and insert "messages"
      match serde_json::to_value(chat_history) {
        Ok(messages_value) => {
          params_map.insert("messages".to_string(), messages_value);
          info!("Inserted 'messages' key into params JSON object.");
        }
        Err(e) => {
          error!("Failed to serialize Vec<ChatMessage> to JSON Value: {}", e);
          return Err(anyhow!(
            "Failed to serialize chat history messages: {}",
            e
          ));
        }
      }
    }
  } else {
    error!("'params' is not a JSON object, cannot add history.");
    return Err(anyhow!("Initial parameters structure is not a JSON object"));
  }

  // --- Step 7: Call the backend's do_generate ---
  info!(
    "Calling backend.do_generate for model '{}'. Final params:\n{}",
    model_name,
    serde_json::to_string_pretty(&params)
      .unwrap_or_else(|_| "Failed to log params".to_string())
  );

  // _____________________________________________________________________________

  let backend_response = transformer_backend
    .do_generate(&prompt, params) // Pass the final, modified params
    .await
    .with_context(|| {
      format!(
        "Backend failed executing do_generate for model '{}'",
        model_name
      )
    })?;
  info!("Received response from backend.do_generate.");

  // --- Step 8: Post-process the generated text ---
  let processed_text = post_process_response(
    backend_response.generated_text,
    &prompt,
    &request.params.post_process,
  );
  info!("Response post-processed.");

  let result = GenerateResult {
    generated_text: processed_text,
  };

  let result = serde_json::to_value(result)
    .context("Failed to serialize final GenerateResult")?;

  info!("do_generate: Result serialized ok. Returning Ok(Response).");
  Ok(Response {
    id: request.id.clone(),
    result: Some(result),
    error: None,
  })
}

pub(super) fn parse_history_text_to_chat_messages(
  history_text: &str,
) -> Vec<ChatMessage> {
  static RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(<\|user\|>|<\|assistant\|>)").unwrap());

  let mut messages = Vec::new();
  let mut last_pos = 0;

  // Default role for any text before the first tag, or after the last assistant tag
  let mut current_role = "user".to_string();

  info!(
    "Parsing history text (len {}): \"{}\"",
    history_text.len(),
    history_text
  ); // Log input

  for mat in RE.find_iter(history_text) {
    // Get the text chunk *before* the tag we just found
    let chunk = history_text[last_pos..mat.start()].trim();

    // Add the chunk with the PREVIOUS role if it's not empty
    if !chunk.is_empty() {
      messages.push(ChatMessage::new(current_role.clone(), chunk.to_string()));
    }

    // Determine the role specified by the CURRENT tag for the *next* chunk
    current_role = if mat.as_str() == "<|user|>" {
      "user".to_string()
    } else {
      "assistant".to_string()
    };

    // Update position to be after the tag for the next iteration
    last_pos = mat.end();
    info!("New last_pos: {}", last_pos);
  }

  if last_pos > history_text.len() {
    error!(
      "PANIC IMMINENT: final last_pos ({}) > history_text.len() ({})",
      last_pos,
      history_text.len()
    );
    return messages; // Return what we have so far
  }
  info!("Slicing final chunk history_text[{}..]", last_pos);

  // Add the final chunk of text after the last tag (if any)
  let final_chunk = history_text[last_pos..].trim();
  if !final_chunk.is_empty() {
    messages.push(ChatMessage::new(current_role, final_chunk.to_string()));
  }

  messages
}
