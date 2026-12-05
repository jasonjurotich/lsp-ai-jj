//! Memory backend that stores document chunks (and their embeddings) in
//! SurrealDB 4 and retrieves context for a prompt by vector search.

mod index;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use lsp_types::{
  DidChangeTextDocumentParams, DidOpenTextDocumentParams, FileRename, Range,
  RenameFilesParams, TextDocumentIdentifier, TextDocumentPositionParams, Uri,
};
use ropey::Rope;
use serde::Deserialize;
use serde_json::Value;
use surrealdb::Surreal;
use surrealdb::engine::any::{Any, connect};
use surrealdb::types::SurrealValue;
use tracing::{error, info, warn};

use super::{ContextAndCodePrompt, MemoryBackend, Prompt, PromptType};
use crate::config::{Config, SurrealDbConfig};
use crate::utils::TOKIO_RUNTIME;

#[derive(Debug, Clone)]
pub(crate) struct SurrealDbStore {
  db: Surreal<Any>,
  config: SurrealDbConfig,
  documents: Arc<Mutex<HashMap<Uri, Rope>>>,
}

/// Row of the vector search.
#[derive(Deserialize, Debug, SurrealValue)]
struct ChunkResult {
  text: String,
}

/// `DEFINE MODEL` cannot take bound parameters, so its name and source are
/// literals. They are only accepted through this allow-list: the model name
/// is an identifier path (`ml::name`) and the source has no quote or
/// backslash, so neither can leave its literal.
fn define_model_sql(config: &SurrealDbConfig) -> Result<String> {
  let name = &config.embedding_model_name;
  let name_ok = !name.is_empty()
    && name
      .chars()
      .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':');
  let loc = &config.model_onnx_location;
  let loc_ok = loc
    .chars()
    .all(|c| c != '\'' && c != '\\' && !c.is_control());
  if !name_ok || !loc_ok {
    bail!(
      "embedding_model_name must be [A-Za-z0-9_:]+ and model_onnx_location \
       must not contain a quote, a backslash or a control character"
    );
  }
  let source = if loc.starts_with("http") {
    format!("URL '{loc}'")
  } else {
    format!("FILE '{}'", loc.strip_prefix("file://").unwrap_or(loc))
  };
  Ok(format!(
    "DEFINE MODEL {name} TYPE ONNX {source} INPUT (text string) \
     OUTPUT (embedding vector<float, {}>);",
    config.embedding_dimension
  ))
}

// Created from the lsp config in languages.toml in helix.
impl SurrealDbStore {
  pub(crate) async fn new(
    config: SurrealDbConfig,
    _main_config: Config,
  ) -> Result<Self> {
    info!(
      "Attempting to connect to SurrealDB at endpoint: {}",
      config.endpoint
    );
    let db: Surreal<Any> = connect(&config.endpoint)
      .await
      .context("Failed to init SurrealDB engine")?;
    let ns = config.namespace.as_deref().unwrap_or("default");
    let dbname = config.database.as_deref().unwrap_or("default");
    db.use_ns(ns)
      .use_db(dbname)
      .await
      .context("Failed to switch SurrealDB NS/DB")?;
    if let (Some(user), Some(pass)) = (&config.username, &config.password) {
      info!("Attempting SurrealDB signin for user: {}", user);
      db.signin(surrealdb::opt::auth::Root {
        username: user.clone(),
        password: pass.clone(),
      })
      .await
      .context("SurrealDB signin failed")?;
      info!("SurrealDB signin successful.");
    } else {
      info!("Connecting to SurrealDB without authentication.");
    }
    info!("SurrealDB connection successful. NS='{ns}', DB='{dbname}'");

    let model = &config.embedding_model_name;
    info!("Checking/Defining SurrealML embedding model: {}", model);
    let define_query = define_model_sql(&config)?;
    info!("Executing Define Model Query: {}", define_query);

    match db.query(&define_query).await.and_then(|r| r.check()) {
      Ok(_) => info!("Successfully executed DEFINE MODEL for '{}'.", model),
      Err(e) => {
        let msg = e.to_string();
        if msg.contains("already exists")
          || (msg.contains("Database ")
            && msg.contains(" already contains a record with the ID "))
        {
          info!("Model '{model}' likely already defined ({msg}). Continuing.");
        } else {
          error!("Failed while trying to define model '{model}': {msg}");
          return Err(anyhow!(e).context(format!(
            "Failed to define or verify SurrealDB model '{model}'"
          )));
        }
      }
    }

    Ok(Self {
      db,
      config,
      documents: Arc::new(Mutex::new(HashMap::new())),
    })
  }

  /// Re-indexes `uri` in the background.
  fn spawn_index(&self, uri: Uri, text: String) {
    let db = self.db.clone();
    let config = self.config.clone();
    TOKIO_RUNTIME.spawn(async move {
      if let Err(e) = index::index_document(db, config, uri.clone(), text).await
      {
        error!("[SurrealDbStore Task] Error indexing {:?}: {:?}", uri, e);
      }
    });
  }

  async fn vector_search(&self, query_text: String) -> Vec<String> {
    let query = "SELECT text FROM type::table($tb) WHERE vector <|similar|> \
                 vector::embed($model, $query) ORDER BY score DESC LIMIT 5;";
    info!("[SurrealDbStore] build_prompt: Executing vector search query.");
    let res = self
      .db
      .query(query)
      .bind(("tb", self.config.table_name.clone()))
      .bind(("model", self.config.embedding_model_name.clone()))
      .bind(("query", query_text))
      .await;
    let mut response = match res {
      Ok(r) => r,
      Err(e) => {
        error!("Vector search query failed: {}. Context will be empty.", e);
        return Vec::new();
      }
    };
    match response.take::<Vec<ChunkResult>>(0) {
      Ok(chunks) => {
        info!("[SurrealDbStore] Found {} relevant chunks.", chunks.len());
        chunks.into_iter().map(|c| c.text).collect()
      }
      Err(e) => {
        error!("Vector search failed: {}. Context will be empty.", e);
        Vec::new()
      }
    }
  }
}

#[async_trait::async_trait]
impl MemoryBackend for SurrealDbStore {
  fn opened_text_document(
    &self,
    params: DidOpenTextDocumentParams,
  ) -> Result<()> {
    let uri = params.text_document.uri;
    let text = params.text_document.text;
    info!("[SurrealDbStore] opened_text_document for URI: {:#?}", uri);
    let rope = Rope::from_str(&text);
    self
      .documents
      .lock()
      .map_err(|e| anyhow!("Mutex poisoned in opened_text_document: {e}"))?
      .insert(uri.clone(), rope);
    info!("[SurrealDbStore] Spawning indexing task for opened document.");
    self.spawn_index(uri, text);
    Ok(())
  }

  fn changed_text_document(
    &self,
    params: DidChangeTextDocumentParams,
  ) -> Result<()> {
    let uri = params.text_document.uri;
    let changes = params.content_changes;
    info!(
      "[SurrealDbStore] changed_text_document for URI: {:?} ({} changes)",
      uri,
      changes.len()
    );
    let new_full_text = {
      let mut docs = self
        .documents
        .lock()
        .map_err(|e| anyhow!("Mutex poisoned in changed_text_document: {e}"))?;
      let Some(rope) = docs.get_mut(&uri) else {
        error!(
          "Received change for untracked document: {:?}. Skipping.",
          uri
        );
        return Ok(());
      };
      if !index::apply_changes(rope, changes, &uri) {
        warn!("[SurrealDbStore] No valid changes applied for {:?}.", uri);
        return Ok(());
      }
      rope.to_string()
    };
    info!(
      "[SurrealDbStore] Rope updated for {:?}. New text length: {}",
      uri,
      new_full_text.len()
    );
    self.spawn_index(uri, new_full_text);
    Ok(())
  }

  fn renamed_files(&self, params: RenameFilesParams) -> Result<()> {
    let db = self.db.clone();
    let table = self.config.table_name.clone();
    let files: Vec<FileRename> = params.files;
    info!(
      "[SurrealDbStore] Spawning rename task for {} files.",
      files.len()
    );
    TOKIO_RUNTIME.spawn(async move {
      for rename in files {
        let res = db
          .query("UPDATE type::table($tb) SET uri = $new WHERE uri = $old;")
          .bind(("tb", table.clone()))
          .bind(("new", rename.new_uri.clone()))
          .bind(("old", rename.old_uri.clone()))
          .await
          .and_then(|r| r.check());
        match res {
          Ok(_) => info!(
            "[SurrealDbStore Task] Updated URI {} -> {}",
            rename.old_uri, rename.new_uri
          ),
          Err(e) => error!(
            "[SurrealDbStore Task] Failed to update URI for {}: {}",
            rename.old_uri, e
          ),
        }
      }
      info!("[SurrealDbStore Task] Finished rename operations.");
    });
    Ok(())
  }

  fn code_action_request(
    &self,
    _text_document_identifier: &TextDocumentIdentifier,
    _range: &Range,
    _trigger: &str,
  ) -> Result<bool> {
    Ok(true)
  }

  fn file_request(
    &self,
    _text_document_identifier: &TextDocumentIdentifier,
  ) -> Result<String> {
    warn!("[SurrealDbStore] file_request: Not implemented, returning empty.");
    Ok(String::new())
  }

  fn get_filter_text(
    &self,
    _position: &TextDocumentPositionParams,
  ) -> Result<String> {
    // Text around the cursor for completion filtering; not used here.
    Ok(String::new())
  }

  async fn build_prompt(
    &self,
    position: &TextDocumentPositionParams,
    _prompt_type: PromptType,
    params: &Value, // static config AND the injected "lsp_ai_query"
  ) -> Result<Prompt> {
    let uri = &position.text_document.uri;
    info!("[SurrealDbStore] build_prompt entered for URI: {:?}", uri);

    let code = {
      let docs = self
        .documents
        .lock()
        .map_err(|e| anyhow!("Mutex poisoned: {}", e))?;
      match docs.get(uri) {
        Some(rope) => rope.to_string(),
        None => {
          warn!("[SurrealDbStore] build_prompt: {:?} not in memory.", uri);
          String::new()
        }
      }
    };

    let query_text = params
      .get("lsp_ai_query")
      .and_then(Value::as_str)
      .unwrap_or_default()
      .to_string();
    let chunks = if query_text.is_empty() {
      warn!("[SurrealDbStore] No 'lsp_ai_query' in params; no vector search.");
      Vec::new()
    } else {
      info!("[SurrealDbStore] Vector search for: '{}'", query_text);
      self.vector_search(query_text).await
    };

    let context = chunks.join("\n\n---\n\n");
    info!("[SurrealDbStore] Final context length: {}", context.len());
    Ok(Prompt::ContextAndCode(ContextAndCodePrompt {
      context,
      code,
      selected_text: None,
    }))
  }
}

#[cfg(test)]
mod tests;
