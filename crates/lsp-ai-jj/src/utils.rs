use std::path::PathBuf;

use anyhow::{Context, anyhow};
use lsp_server::ResponseError;
use serde_json::Value;
use std::sync::LazyLock;
use tokio::runtime;
use tree_sitter::Tree;

use crate::{config::ChatMessage, memory_backends::ContextAndCodePrompt};

pub(crate) static TOKIO_RUNTIME: LazyLock<runtime::Runtime> =
  LazyLock::new(|| {
    runtime::Builder::new_multi_thread()
      .worker_threads(4)
      .enable_all()
      .build()
      .expect("Error building tokio runtime")
  });

pub(crate) trait ToResponseError {
  fn to_response_error(&self, code: i32) -> ResponseError;
}

impl ToResponseError for anyhow::Error {
  fn to_response_error(&self, code: i32) -> ResponseError {
    ResponseError {
      code,
      message: self.to_string(),
      data: None,
    }
  }
}

pub(crate) fn tokens_to_estimated_characters(tokens: usize) -> usize {
  tokens * 4
}

pub(crate) fn format_chat_messages(
  messages: &[ChatMessage],
  prompt: &ContextAndCodePrompt,
) -> Vec<ChatMessage> {
  messages
    .iter()
    .map(|m| {
      ChatMessage::new(
        m.role.to_owned(),
        format_prompt_in_str(&m.content, prompt),
      )
    })
    .collect()
}

pub(crate) fn format_prompt_in_str(
  s: &str,
  prompt: &ContextAndCodePrompt,
) -> String {
  s.replace("{CONTEXT}", &prompt.context)
    .replace("{CODE}", &prompt.code)
    .replace(
      "{SELECTED_TEXT}",
      prompt.selected_text.as_deref().unwrap_or_default(),
    )
}

pub(crate) fn format_prompt(prompt: &ContextAndCodePrompt) -> String {
  format!("{}\n\n{}", prompt.context, prompt.code)
}

pub(crate) fn parse_tree(
  uri: &str,
  contents: &str,
  old_tree: Option<&Tree>,
) -> anyhow::Result<Tree> {
  let path = std::path::Path::new(uri);
  let extension = path.extension().map(|x| x.to_string_lossy());
  let extension = extension.as_deref().unwrap_or("");
  let mut parser = utils_tree_sitter::get_parser_for_extension(extension)?;
  parser
    .parse(contents, old_tree)
    .with_context(|| format!("parsing tree failed for {uri}"))
}

pub(crate) fn format_file_chunk(
  uri: &str,
  excerpt: &str,
  root_uri: Option<&str>,
) -> String {
  let path = match root_uri {
    Some(root_uri) => {
      if uri.starts_with(root_uri) {
        &uri[root_uri.chars().count()..]
      } else {
        uri
      }
    }
    None => uri,
  };
  format!(
    r#"--{path}--
{excerpt}"#,
  )
}

pub(crate) fn validate_file_exists(path: &str) -> anyhow::Result<PathBuf> {
  let path = PathBuf::from(path);
  if path.is_file() {
    Ok(path)
  } else {
    Err(anyhow!("File doesn't exist: {}", path.display()))
  }
}

pub(crate) fn merge_json(a: &mut Value, b: &Value) {
  match (a, b) {
    (&mut Value::Object(ref mut a), Value::Object(b)) => {
      for (k, v) in b {
        merge_json(a.entry(k.clone()).or_insert(Value::Null), v);
      }
    }
    (&mut Value::Array(ref mut a), Value::Array(b)) => {
      a.extend(b.clone());
    }
    (a, b) => {
      *a = b.clone();
    }
  }
}

/// The HTTP client every backend uses. It runs on the post-quantum,
/// pure-Rust TLS provider (oxitls), installed here as well as in `main` so
/// that code paths which never run `main` (unit tests) have it too.
pub(crate) fn http_client() -> reqwest::Client {
  static CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    let _ = oxitls_rustcrypto_provider::provider().install_default();
    reqwest::Client::new()
  });
  CLIENT.clone()
}
