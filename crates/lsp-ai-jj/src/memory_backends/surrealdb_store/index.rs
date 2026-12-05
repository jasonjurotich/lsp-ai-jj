//! Chunking and (re)indexing of one document in SurrealDB, and applying LSP
//! edits to the in-memory copy of a document.

use anyhow::{Context, Result, anyhow};
use lsp_types::{Position, TextDocumentContentChangeEvent, Uri};
use ropey::Rope;
use splitter_tree_sitter::TreeSitterCodeSplitter;
use surrealdb::Surreal;
use surrealdb::engine::any::Any;
use text_splitter::{ChunkConfig, TextSplitter};
use tracing::{error, info, warn};

use crate::config::{SurrealDbConfig, ValidSplitter};

fn lsp_position_to_char_index(pos: &Position, rope: &Rope) -> Result<usize> {
  let line_idx = pos.line as usize;
  if line_idx > rope.len_lines().saturating_sub(1) {
    return Err(anyhow!(
      "LSP position line {} out of bounds ({} lines)",
      line_idx,
      rope.len_lines()
    ));
  }
  let line = rope.line(line_idx);
  // LSP character is UTF-16 code units, Ropey uses char indices.
  let char_idx = line
    .try_utf16_cu_to_char(pos.character as usize)
    .with_context(|| {
      format!(
        "LSP position character {} out of bounds for line {}",
        pos.character, line_idx
      )
    })?;
  Ok(rope.line_to_char(line_idx) + char_idx)
}

/// Applies the LSP changes to `rope` in order. Returns whether any change
/// was applied. A full-text change replaces everything and ends the batch.
pub(super) fn apply_changes(
  rope: &mut Rope,
  changes: Vec<TextDocumentContentChangeEvent>,
  uri: &Uri,
) -> bool {
  let mut applied = false;
  for change in changes {
    let Some(range) = change.range else {
      info!("[SurrealDbStore] Received full text change for {:?}", uri);
      *rope = Rope::from_str(&change.text);
      return true;
    };
    let start = lsp_position_to_char_index(&range.start, rope);
    let end = lsp_position_to_char_index(&range.end, rope);
    match (start, end) {
      (Ok(start_char), Ok(end_char)) => {
        if start_char > end_char || end_char > rope.len_chars() {
          error!(
            "Invalid change range: start={}, end={}, rope_len={}. \
             Skipping change for {:?}",
            start_char,
            end_char,
            rope.len_chars(),
            uri
          );
          continue;
        }
        rope.remove(start_char..end_char);
        rope.insert(start_char, &change.text);
        applied = true;
      }
      (Err(e), _) => error!(
        "Failed to convert START position {:?} for {:?}: {:?}. Skipping change.",
        range.start, uri, e
      ),
      (_, Err(e)) => error!(
        "Failed to convert END position {:?} for {:?}: {:?}. Skipping change.",
        range.end, uri, e
      ),
    }
  }
  applied
}

fn text_chunks(text: &str, chunk_size: usize) -> Vec<String> {
  TextSplitter::new(ChunkConfig::new(chunk_size).with_trim(true))
    .chunks(text)
    .map(String::from)
    .collect()
}

/// The file extension of a `file:` URI, used to pick a tree-sitter parser.
fn file_extension(uri: &Uri) -> Option<&str> {
  if uri.scheme().map(|s| s.as_str()) != Some("file") {
    return None;
  }
  std::path::Path::new(uri.path().as_str())
    .extension()
    .and_then(|os_str| os_str.to_str())
}

fn tree_sitter_chunks(
  uri: &Uri,
  text: &str,
  chunk_size: usize,
  chunk_overlap: usize,
) -> Result<Vec<String>> {
  let ext = file_extension(uri)
    .with_context(|| format!("no file extension for {}", uri.as_str()))?;
  let mut parser = utils_tree_sitter::get_parser_for_extension(ext)
    .map_err(|e| anyhow!("no parser for extension '{ext}': {e:?}"))?;
  let tree = parser
    .parse(text, None)
    .context("tree-sitter parsing returned None")?;
  let splitter = TreeSitterCodeSplitter::new(chunk_size, chunk_overlap)
    .map_err(|e| anyhow!("creating TreeSitterCodeSplitter: {e:?}"))?;
  let chunks = splitter
    .split(&tree, text.as_bytes())
    .map_err(|e| anyhow!("TreeSitter split failed: {e:?}"))?;
  Ok(chunks.into_iter().map(|c| c.text.to_string()).collect())
}

fn chunk_document(
  config: &SurrealDbConfig,
  uri: &Uri,
  text: &str,
) -> Vec<String> {
  match &config.splitter {
    ValidSplitter::TextSplitter(c) => {
      info!(
        "[INDEX_TASK] Using TextSplitter for {} with chunk size: {}",
        uri.as_str(),
        c.chunk_size
      );
      text_chunks(text, c.chunk_size)
    }
    ValidSplitter::TreeSitter(c) => {
      match tree_sitter_chunks(uri, text, c.chunk_size, c.chunk_overlap) {
        Ok(chunks) => {
          info!(
            "[INDEX_TASK] Split into {} chunks using TreeSitterCodeSplitter.",
            chunks.len()
          );
          chunks
        }
        Err(e) => {
          warn!(
            "[INDEX_TASK] {e:#}. Falling back to text splitter for {}.",
            uri.as_str()
          );
          text_chunks(text, c.chunk_size)
        }
      }
    }
  }
}

/// Deletes the stored chunks of `uri`, then stores and embeds the new ones.
pub(super) async fn index_document(
  db: Surreal<Any>,
  config: SurrealDbConfig,
  uri: Uri,
  text: String,
) -> Result<()> {
  let uri_string = uri.to_string();
  info!("[INDEX_TASK] Starting indexing for {}", uri_string);

  db.query("DELETE type::table($tb) WHERE uri = $uri;")
    .bind(("tb", config.table_name.clone()))
    .bind(("uri", uri_string.clone()))
    .await
    .and_then(|r| r.check())
    .with_context(|| format!("Failed to delete old chunks for {uri_string}"))?;
  info!("[INDEX_TASK] Deleted old chunks for {}", uri_string);

  let chunks = chunk_document(&config, &uri, &text);
  info!(
    "[INDEX_TASK] Total chunks generated for {}: {}",
    uri_string,
    chunks.len()
  );

  for (i, chunk) in chunks.into_iter().enumerate() {
    if chunk.trim().is_empty() {
      warn!("[INDEX_TASK] Skipping empty chunk {} for {}", i, uri_string);
      continue;
    }
    let res = db
      .query(
        "CREATE type::table($tb) SET text = $text, uri = $uri, \
         embedding = vector::embed($model, $text);",
      )
      .bind(("tb", config.table_name.clone()))
      .bind(("text", chunk))
      .bind(("uri", uri_string.clone()))
      .bind(("model", config.embedding_model_name.clone()))
      .await
      .and_then(|r| r.check());
    match res {
      Ok(_) => info!("[INDEX_TASK] Inserted chunk {} for {}", i, uri_string),
      Err(e) => error!(
        "[INDEX_TASK] Failed to insert chunk {} for {}: {}",
        i, uri_string, e
      ),
    }
  }
  info!("[INDEX_TASK] Finished indexing for {}", uri_string);
  Ok(())
}
