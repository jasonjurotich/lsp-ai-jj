use super::*;

#[async_trait::async_trait]
impl MemoryBackend for FileStore {
  #[instrument(skip(self))]
  fn get_filter_text(
    &self,
    position: &TextDocumentPositionParams,
  ) -> anyhow::Result<String> {
    let rope = self
      .file_map
      .read()
      .get(position.text_document.uri.as_str())
      .context("Error file not found")?
      .rope
      .clone();
    let line = rope
      .get_line(position.position.line as usize)
      .context("Error getting filter text")?
      .get_slice(0..position.position.character as usize)
      .context("Error getting filter text")?
      .to_string();
    Ok(line)
  }

  #[instrument(skip(self))]
  fn code_action_request(
    &self,
    text_document_identifier: &TextDocumentIdentifier,
    _range: &Range,
    trigger: &str,
  ) -> anyhow::Result<bool> {
    Ok(
      self
        .file_map
        .read()
        .get(text_document_identifier.uri.as_str())
        .context("Error file not found")?
        .rope
        .chunks()
        .find(|x| x.contains(trigger))
        .is_some(),
    )
  }

  #[instrument(skip(self))]
  fn file_request(
    &self,
    text_document_identifier: &TextDocumentIdentifier,
  ) -> anyhow::Result<String> {
    Ok(
      self
        .file_map
        .read()
        .get(text_document_identifier.uri.as_str())
        .context("Error file not found")?
        .rope
        .to_string(),
    )
  }

  #[instrument(skip(self))]
  async fn build_prompt(
    &self,
    position: &TextDocumentPositionParams,
    prompt_type: PromptType,
    params: &Value,
  ) -> anyhow::Result<Prompt> {
    let params: MemoryRunParams = params.into();
    self.build_code(position, prompt_type, params, true)
  }

  #[instrument(skip(self))]
  fn opened_text_document(
    &self,
    params: lsp_types::DidOpenTextDocumentParams,
  ) -> anyhow::Result<()> {
    let uri = params.text_document.uri.to_string();
    self.add_new_file(&uri, params.text_document.text);
    if let Err(e) = self.maybe_do_crawl(Some(uri)) {
      error!("{e:?}")
    }
    Ok(())
  }

  #[instrument(skip(self))]
  fn changed_text_document(
    &self,
    params: lsp_types::DidChangeTextDocumentParams,
  ) -> anyhow::Result<()> {
    let uri = params.text_document.uri.to_string();
    let mut file_map = self.file_map.write();
    let file = file_map.get_mut(&uri).with_context(|| {
      format!("Trying to get file that does not exist {uri}")
    })?;
    for change in params.content_changes {
      // If range is ommitted, text is the new text of the document
      if let Some(range) = change.range {
        // Record old positions
        let (old_end_position, old_end_byte) = {
          let last_line_index = file.rope.len_lines() - 1;
          (
            file
              .rope
              .get_line(last_line_index)
              .context("getting last line for edit")
              .map(|last_line| {
                Point::new(last_line_index, last_line.len_chars())
              }),
            file.rope.bytes().count(),
          )
        };
        // Update the document
        let start_index = file.rope.line_to_char(range.start.line as usize)
          + range.start.character as usize;
        let end_index = file.rope.line_to_char(range.end.line as usize)
          + range.end.character as usize;
        file.rope.remove(start_index..end_index);
        file.rope.insert(start_index, &change.text);
        // Set new end positions
        let (new_end_position, new_end_byte) = {
          let last_line_index = file.rope.len_lines() - 1;
          (
            file
              .rope
              .get_line(last_line_index)
              .context("getting last line for edit")
              .map(|last_line| {
                Point::new(last_line_index, last_line.len_chars())
              }),
            file.rope.bytes().count(),
          )
        };
        // Update the tree
        if self.params.build_tree {
          let mut old_tree = file.tree.take();
          let start_byte = file
            .rope
            .try_line_to_char(range.start.line as usize)
            .and_then(|start_char| {
              file
                .rope
                .try_char_to_byte(start_char + range.start.character as usize)
            })
            .map_err(anyhow::Error::msg);
          if let Some(old_tree) = &mut old_tree {
            match (start_byte, old_end_position, new_end_position) {
              (Ok(start_byte), Ok(old_end_position), Ok(new_end_position)) => {
                old_tree.edit(&InputEdit {
                  start_byte,
                  old_end_byte,
                  new_end_byte,
                  start_position: Point::new(
                    range.start.line as usize,
                    range.start.character as usize,
                  ),
                  old_end_position,
                  new_end_position,
                });
                file.tree = match parse_tree(
                  &uri,
                  &file.rope.to_string(),
                  Some(old_tree),
                ) {
                  Ok(tree) => Some(tree),
                  Err(e) => {
                    error!("failed to edit tree: {e:?}");
                    None
                  }
                };
              }
              (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                error!("failed to build tree edit: {e:?}");
              }
            }
          }
        }
      } else {
        file.rope = Rope::from_str(&change.text);
        if self.params.build_tree {
          file.tree = match parse_tree(&uri, &change.text, None) {
            Ok(tree) => Some(tree),
            Err(e) => {
              error!("failed to parse new tree: {e:?}");
              None
            }
          };
        }
      }
    }
    self.accessed_files.lock().shift_insert(0, uri);
    Ok(())
  }

  #[instrument(skip(self))]
  fn renamed_files(
    &self,
    params: lsp_types::RenameFilesParams,
  ) -> anyhow::Result<()> {
    for file_rename in params.files {
      let mut file_map = self.file_map.write();
      if let Some(rope) = file_map.remove(&file_rename.old_uri) {
        file_map.insert(file_rename.new_uri, rope);
      }
    }
    Ok(())
  }
}
