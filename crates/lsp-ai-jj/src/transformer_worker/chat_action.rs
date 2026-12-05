use super::*;

pub(super) async fn do_chat_code_action_resolve(
  action: &config::Chat,
  transformer_backends: Arc<
    HashMap<String, Box<dyn TransformerBackend + Send + Sync>>,
  >,
  memory_backend_tx: std::sync::mpsc::Sender<memory_worker::WorkerRequest>,
  request: &CodeActionResolveRequest,
  app_config: &Config,
) -> Result<CodeAction> {
  // Use anyhow::Result explicitly
  info!(
    "Entered do_chat_code_action_resolve for model '{}' (request id: {:?})",
    action.model, request.id
  );

  // --- Get Backend ---
  let transformer_backend =
    transformer_backends.get(&action.model).with_context(|| {
      format!("Model '{}' not found in backends map", action.model)
    })?;
  info!("Found transformer backend for model: {}", action.model);

  // --- Get Request Data ---
  let data: CodeActionResolveData = serde_json::from_value(
    request
      .params
      .data
      .clone()
      .context("Missing 'data' in resolve request")?,
  )
  .context("Deserializing CodeActionResolveData failed")?;
  info!(
    "Deserialized CodeActionResolveData for URI: {:#?}",
    data.text_document.uri
  );

  // --- Get Full File Text ---
  let (file_tx, file_rx) = oneshot::channel();
  info!(
    "Requesting file text from memory worker for URI: {:#?}",
    data.text_document.uri
  );
  memory_backend_tx.send(memory_worker::WorkerRequest::File(
    FileRequest::new(
      TextDocumentIdentifier {
        uri: data.text_document.uri.clone(),
      },
      file_tx,
    ),
  ))?;
  let file_text = file_rx
    .await
    .context("Receiving file text from memory worker failed")?;
  info!("Received file text (length {}).", file_text.len());

  // --- Find History Text ---
  let (messages_text, text_edit_line, text_edit_char) =
    if action.trigger.is_empty() {
      info!("Chat action trigger is empty, using full file text.");
      (
        file_text.as_str(),
        file_text.lines().count(),
        file_text.lines().last().unwrap_or("").chars().count(),
      )
      // ... (logic as before) ...
    } else {
      info!("Splitting file text using trigger: '{}'", action.trigger);
      let mut split = file_text.splitn(2, &action.trigger);
      let before_trigger =
        split.next().context("Trigger not found in file text")?;
      let messages_text_slice =
        split.next().context("Text after trigger not found")?;
      let before_lines = before_trigger.lines().count();
      let history_lines = messages_text_slice.lines().count();
      let last_history_line_len = messages_text_slice
        .lines()
        .last()
        .unwrap_or("")
        .chars()
        .count();
      info!(
        "Found text after trigger (length {}).",
        messages_text_slice.len()
      );
      (
        messages_text_slice,
        before_lines + history_lines,
        last_history_line_len,
      )
      // ... (logic as before) ...
    };
  info!(
    "History text to parse (messages_text):\n---\n{}\n---",
    messages_text
  );
  info!(
    "Calculated insertion point: line={}, char={}",
    text_edit_line, text_edit_char
  );

  // --- Parse History ---
  info!("Calling parse_history_text_to_chat_messages...");
  let mut chat_history = parse_history_text_to_chat_messages(messages_text);
  info!("Parsed {} messages.", chat_history.len());

  // --- Prepare parameters ---
  let mut params_map = action.parameters.clone(); // Type is HashMap<String, Value>
  info!(
    "Initial params from action config (as HashMap): {:?}",
    params_map
  );

  // --- >>> ADD Query Extraction & Injection <<< ---
  // Get the last user message content as the query for context retrieval
  let user_query_text = chat_history
    .last() // Use the chat_history we just parsed
    .filter(|msg| msg.role == "user") // Make sure it's a user message
    .map(|msg| msg.content.clone()) // Get the content String
    .unwrap_or_default(); // Use empty string if not found

  if !user_query_text.is_empty() {
    info!(
      "[CHAT_RESOLVE] Extracted user query for context search: '{}'",
      user_query_text
    );
    // Add the extracted query to the params_map using a special key
    params_map
      .insert("lsp_ai_query".to_string(), Value::String(user_query_text));
    info!("[CHAT_RESOLVE] Injected query into params_map.");
  } else {
    warn!(
      "[CHAT_RESOLVE] Could not extract last user message as query for context search."
    );
  }
  // --- >>> END Query Extraction & Injection <<< ---

  let model_name = &action.model;
  let model_config_option = app_config.config.models.get(model_name);

  let is_gemini =
    matches!(model_config_option, Some(config::ValidModel::Gemini(_)));
  info!("Model '{}' is_gemini = {}", model_name, is_gemini);

  // Modify the params_map directly
  if is_gemini {
    info!("Preparing Gemini 'contents'.");
    params_map.remove("messages");
    let gemini_contents: Vec<GeminiContent> = chat_history
      .into_iter()
      .map(|msg| GeminiContent::new(msg.role, vec![Part { text: msg.content }]))
      .collect();
    info!(
      "Converted {} messages to GeminiContent.",
      gemini_contents.len()
    );

    // Serialize and insert "contents" with explicit error handling
    match serde_json::to_value(gemini_contents) {
      Ok(contents_val) => {
        params_map.insert("contents".to_string(), contents_val);
        info!("Inserted 'contents' key into params HashMap.");
      }
      Err(e) => {
        // Log the specific error
        error!(
          "Failed to serialize Vec<GeminiContent> to JSON Value: {}",
          e
        );
        // Return a new anyhow Error, adding context
        return Err(anyhow!(e).context("Serializing Gemini contents failed"));
      }
    }
  } else {
    // Non-Gemini
    info!("Preparing non-Gemini 'messages'.");
    params_map.remove("contents");
    let original_len = chat_history.len();
    chat_history.retain(|msg| !msg.content.trim().is_empty()); // Filter empty
    if chat_history.len() < original_len {
      warn!(
        "Filtered {} empty messages.",
        original_len - chat_history.len()
      );
    }
    info!("Using {} non-empty messages.", chat_history.len());

    // Serialize Vec<ChatMessage> and insert "messages" with explicit error handling
    match serde_json::to_value(chat_history) {
      Ok(messages_val) => {
        params_map.insert("messages".to_string(), messages_val);
        info!("Inserted 'messages' key into params HashMap.");
      }
      Err(e) => {
        // Log the specific error
        error!("Failed to serialize Vec<ChatMessage> to JSON Value: {}", e);
        // Return a new anyhow Error, adding context
        return Err(anyhow!(e).context("Serializing ChatMessages failed"));
      }
    }
  }

  // Convert the final HashMap back to a serde_json::Value
  let final_params_value = match serde_json::to_value(&params_map) {
    Ok(val) => val,
    Err(e) => {
      // Log the specific error
      error!("Failed to serialize final params_map back to Value: {}", e);
      // Return a new anyhow Error, adding context
      return Err(anyhow!(e).context("Serializing final parameters map"));
    }
  };
  info!(
    "Final params Value prepared for backend call:\n{}",
    serde_json::to_string_pretty(&final_params_value).unwrap_or_default()
  );

  // --- Build the Prompt object ---
  let prompt_position = TextDocumentPositionParams {
    text_document: data.text_document.clone(),
    position: data.range.start, // Use the start of the range where action was triggered
  };

  let (prompt_tx, prompt_rx) = oneshot::channel();
  info!("Requesting prompt object from memory worker.");
  memory_backend_tx.send(memory_worker::WorkerRequest::Prompt(
    PromptRequest::new(
      prompt_position,
      transformer_backend.get_prompt_type(&final_params_value)?,
      final_params_value.clone(),
      prompt_tx,
    ),
  ))?;
  let prompt = prompt_rx.await.context("Receiving prompt object failed")?;
  info!("Received prompt object.");

  // --- Call the Backend ---
  info!("Calling backend.do_completion (model '{}').", action.model);

  info!(
    "[CHAT_RESOLVE] FINAL params Value being sent to backend.do_completion:\n{}",
    serde_json::to_string_pretty(&final_params_value)
      .unwrap_or_else(|e| format!("Error logging final params: {}", e))
  );

  let backend_response = transformer_backend
    .do_completion(&prompt, final_params_value) // Use final Value
    .await
    .with_context(|| {
      format!("Backend do_completion failed for model '{}'", action.model)
    })?; // This propagates Err from backend

  info!("Received response from backend");

  // --- Format response and create Edit ---
  let response_text = backend_response.insert_text.trim();
  let formatted_insert_text =
    format!("\n\n<|assistant|>\n{}\n\n<|user|>\n", response_text);
  info!("Formatted response for insertion.");

  let edit = TextEdit::new(
    // Insert at the calculated end point of the history text
    Range::new(
      Position::new(text_edit_line as u32, text_edit_char as u32),
      Position::new(text_edit_line as u32, text_edit_char as u32),
    ),
    formatted_insert_text,
  );

  #[expect(
    clippy::mutable_key_type,
    reason = "lsp_types::WorkspaceEdit keys its changes by Uri"
  )]
  let changes = HashMap::from([(data.text_document.uri, vec![edit])]);
  info!("Created TextEdit.");

  // --- Return CodeAction ---
  info!("Successfully resolving CodeAction.");
  Ok(CodeAction {
    title: action.action_display_name.clone(), // Use original title
    edit: Some(WorkspaceEdit {
      changes: Some(changes),
      ..Default::default()
    }),
    kind: None, // Keep other fields as needed or default
    diagnostics: None,
    command: None,
    is_preferred: None,
    disabled: None,
    data: None, // Resolved actions usually don't need original data
  })
}
