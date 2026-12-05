use super::*;

#[async_trait::async_trait]
impl MemoryBackend for VectorStore {
  #[instrument(skip(self))]
  fn code_action_request(
    &self,
    text_document_identifier: &TextDocumentIdentifier,
    range: &Range,
    trigger: &str,
  ) -> anyhow::Result<bool> {
    self.file_store.code_action_request(
      text_document_identifier,
      range,
      trigger,
    )
  }

  #[instrument(skip(self))]
  fn file_request(
    &self,
    text_document_identifier: &TextDocumentIdentifier,
  ) -> anyhow::Result<String> {
    self.file_store.file_request(text_document_identifier)
  }

  #[instrument(skip(self))]
  fn opened_text_document(
    &self,
    params: DidOpenTextDocumentParams,
  ) -> anyhow::Result<()> {
    let uri = params.text_document.uri.to_string();
    self.file_store.opened_text_document(params)?;

    let file_map = self.file_store.file_map().read();
    let file = file_map.get(&uri).context("file not found")?;
    let chunks = self.splitter.split(&uri, file);
    self.upsert_chunks(&uri, chunks);

    if let Err(e) = self.maybe_do_crawl(Some(uri)) {
      error!("{e:?}")
    }
    Ok(())
  }

  #[instrument(skip(self))]
  fn changed_text_document(
    &self,
    params: DidChangeTextDocumentParams,
  ) -> anyhow::Result<()> {
    let uri = params.text_document.uri.to_string();
    self.file_store.changed_text_document(params.clone())?;
    self.debounce_tx.send(uri)?;
    Ok(())
  }

  #[instrument(skip(self))]
  fn renamed_files(&self, params: RenameFilesParams) -> anyhow::Result<()> {
    // TODO: Finish this
    self.file_store.renamed_files(params.clone())?;
    for file in params.files {
      let uri = file.new_uri;
      let old_uri = file.old_uri;
      if let Err(e) = self.vector_store.write().rename_file(&old_uri, &uri) {
        error!("{e:?}");
      }
    }
    Ok(())
  }

  #[instrument(skip(self))]
  fn get_filter_text(
    &self,
    position: &TextDocumentPositionParams,
  ) -> anyhow::Result<String> {
    self.file_store.get_filter_text(position)
  }

  #[instrument(skip(self))]
  async fn build_prompt(
    &self,
    position: &TextDocumentPositionParams,
    prompt_type: PromptType,
    params: &Value,
  ) -> anyhow::Result<Prompt> {
    let params: MemoryRunParams = params.into();
    let chunk_size = self.splitter.chunk_size();
    let total_allowed_characters =
      tokens_to_estimated_characters(params.max_context);

    // Build the query
    let query = self
      .file_store
      .get_characters_around_position(position, chunk_size)?;

    // Build the prompt
    let mut file_store_params = params.clone();
    file_store_params.max_context = chunk_size;
    let code = self.file_store.build_code(
      position,
      prompt_type,
      file_store_params,
      false,
    )?;

    // Get the byte of the cursor
    let cursor_byte = self.file_store.position_to_byte(position)?;

    // Get the embedding
    let embedding = self
      .embedding_model
      .embed(vec![&query], EmbeddingPurpose::Retrieval)
      .await?
      .into_iter()
      .nth(0)
      .context("no embeddings returned")?;

    // Get the context
    let limit = (total_allowed_characters / chunk_size).saturating_sub(1);
    let context = self
      .vector_store
      .read()
      .search(
        limit,
        None,
        embedding,
        position.text_document.uri.as_str(),
        cursor_byte,
      )?
      .join("\n\n");

    // Reconstruct the prompts
    Ok(match code {
      Prompt::ContextAndCode(context_and_code) => {
        Prompt::ContextAndCode(ContextAndCodePrompt {
          context: context.to_owned(),
          code: format_file_chunk(
            position.text_document.uri.as_str(),
            &context_and_code.code,
            self.config.client_params.root_uri.as_deref(),
          ),
          selected_text: None,
        })
      }
      Prompt::Fim(fim) => Prompt::Fim(FIMPrompt {
        prompt: format!("{context}\n\n{}", fim.prompt),
        suffix: fim.suffix,
      }),
    })
  }
}
