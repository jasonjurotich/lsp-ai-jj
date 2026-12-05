use anyhow::Context;
use indexmap::IndexSet;
use lsp_types::{Range, TextDocumentIdentifier, TextDocumentPositionParams};
use parking_lot::{Mutex, RwLock};
use ropey::Rope;
use serde_json::Value;
use std::{collections::HashMap, io::Read, str::FromStr};
use tracing::{error, instrument, warn};
use tree_sitter::{InputEdit, Point, Tree};

use crate::{
  config::{self, Config},
  crawl::Crawl,
  utils::{parse_tree, tokens_to_estimated_characters},
};

use super::{
  ContextAndCodePrompt, FIMPrompt, MemoryBackend, MemoryRunParams, Prompt,
  PromptType,
};

#[derive(Default)]
pub(crate) struct AdditionalFileStoreParams {
  build_tree: bool,
}

impl AdditionalFileStoreParams {
  pub(crate) fn new(build_tree: bool) -> Self {
    Self { build_tree }
  }
}

#[derive(Clone)]
pub(crate) struct File {
  rope: Rope,
  tree: Option<Tree>,
}

impl File {
  fn new(rope: Rope, tree: Option<Tree>) -> Self {
    Self { rope, tree }
  }

  pub(crate) fn rope(&self) -> &Rope {
    &self.rope
  }

  pub(crate) fn tree(&self) -> Option<&Tree> {
    self.tree.as_ref()
  }
}

pub(crate) struct FileStore {
  params: AdditionalFileStoreParams,
  file_map: RwLock<HashMap<String, File>>,
  accessed_files: Mutex<IndexSet<String>>,
  crawl: Option<Mutex<Crawl>>,
}

impl FileStore {
  pub(crate) fn new(
    mut file_store_config: config::FileStore,
    config: Config,
  ) -> anyhow::Result<Self> {
    let crawl = file_store_config
      .crawl
      .take()
      .map(|x| Mutex::new(Crawl::new(x, config.clone())));
    let s = Self {
      params: AdditionalFileStoreParams::default(),
      file_map: RwLock::new(HashMap::new()),
      accessed_files: Mutex::new(IndexSet::new()),
      crawl,
    };
    if let Err(e) = s.maybe_do_crawl(None) {
      error!("{e:?}")
    }
    Ok(s)
  }

  pub(crate) fn new_with_params(
    mut file_store_config: config::FileStore,
    config: Config,
    params: AdditionalFileStoreParams,
  ) -> anyhow::Result<Self> {
    let crawl = file_store_config
      .crawl
      .take()
      .map(|x| Mutex::new(Crawl::new(x, config.clone())));
    let s = Self {
      params,
      file_map: RwLock::new(HashMap::new()),
      accessed_files: Mutex::new(IndexSet::new()),
      crawl,
    };
    if let Err(e) = s.maybe_do_crawl(None) {
      error!("{e:?}")
    }
    Ok(s)
  }

  fn add_new_file(&self, uri: &str, contents: String) {
    let tree = if self.params.build_tree {
      match parse_tree(uri, &contents, None) {
        Ok(tree) => Some(tree),
        Err(e) => {
          warn!(
            "Failed to parse tree for {uri} with error {e}, falling back to no tree"
          );
          None
        }
      }
    } else {
      None
    };
    self
      .file_map
      .write()
      .insert(uri.to_string(), File::new(Rope::from_str(&contents), tree));
    self.accessed_files.lock().insert(uri.to_string());
  }

  fn maybe_do_crawl(
    &self,
    triggered_file: Option<String>,
  ) -> anyhow::Result<()> {
    let mut total_bytes = 0;
    let mut current_bytes = 0;
    if let Some(crawl) = &self.crawl {
      crawl
        .lock()
        .maybe_do_crawl(triggered_file, |config, path| {
          // Break if total bytes is over the max crawl memory
          if total_bytes as u64 >= config.max_crawl_memory {
            warn!("Ending crawl early due to `max_crawl_memory` resetraint");
            return Ok(false);
          }
          // This means it has been opened before
          let insert_uri = format!("file:///{path}");
          if self.file_map.read().contains_key(&insert_uri) {
            return Ok(true);
          }
          // Open the file and see if it is small enough to read
          let mut f = std::fs::File::open(path)?;
          let metadata = f.metadata()?;
          if metadata.len() > config.max_file_size {
            warn!("Skipping file: {path} because it is too large");
            return Ok(true);
          }
          // Read the file contents
          let mut contents = vec![];
          f.read_to_end(&mut contents)?;
          let contents = String::from_utf8(contents)?;
          current_bytes += contents.len();
          total_bytes += contents.len();
          self.add_new_file(&insert_uri, contents);
          Ok(true)
        })?;
    }
    Ok(())
  }

  fn get_rope_for_position(
    &self,
    position: &TextDocumentPositionParams,
    characters: usize,
    pull_from_multiple_files: bool,
  ) -> anyhow::Result<(Rope, usize)> {
    // Get the rope and set our initial cursor index
    let current_document_uri = position.text_document.uri.to_string();
    let mut rope = self
      .file_map
      .read()
      .get(&current_document_uri)
      .context("Error file not found")?
      .rope
      .clone();
    let mut cursor_index = rope.line_to_char(position.position.line as usize)
      + position.position.character as usize;
    // Add to our rope if we need to
    for file in self
      .accessed_files
      .lock()
      .iter()
      .filter(|f| **f != current_document_uri)
    {
      let needed = characters.saturating_sub(rope.len_chars() + 1);
      if needed == 0 || !pull_from_multiple_files {
        break;
      }
      let file_map = self.file_map.read();
      let r = &file_map.get(file).context("Error file not found")?.rope;
      let slice_max = needed.min(r.len_chars() + 1);
      let rope_str_slice = r
        .get_slice(0..slice_max - 1)
        .context("Error getting slice")?
        .to_string();
      rope.insert(0, "\n");
      rope.insert(0, &rope_str_slice);
      cursor_index += slice_max;
    }
    Ok((rope, cursor_index))
  }

  pub(crate) fn get_characters_around_position(
    &self,
    position: &TextDocumentPositionParams,
    characters: usize,
  ) -> anyhow::Result<String> {
    let rope = self
      .file_map
      .read()
      .get(position.text_document.uri.as_str())
      .context("Error file not found")?
      .rope
      .clone();
    let cursor_index = rope.line_to_char(position.position.line as usize)
      + position.position.character as usize;
    let start = cursor_index.saturating_sub(characters / 2);
    let end = rope
      .len_chars()
      .min(cursor_index + (characters - (cursor_index - start)));
    let rope_slice = rope
      .get_slice(start..end)
      .context("Error getting rope slice")?;
    Ok(rope_slice.to_string())
  }

  pub(crate) fn build_code(
    &self,
    position: &TextDocumentPositionParams,
    prompt_type: PromptType,
    params: MemoryRunParams,
    pull_from_multiple_files: bool,
  ) -> anyhow::Result<Prompt> {
    let (mut rope, cursor_index) = self.get_rope_for_position(
      position,
      params.max_context,
      pull_from_multiple_files,
    )?;

    Ok(match prompt_type {
      PromptType::ContextAndCode => {
        if params.is_for_chat {
          let max_length = tokens_to_estimated_characters(params.max_context);
          let start = cursor_index.saturating_sub(max_length / 2);
          let end = rope
            .len_chars()
            .min(cursor_index + (max_length - (cursor_index - start)));

          rope.insert(cursor_index, "<CURSOR>");
          let rope_slice = rope
            .get_slice(start..end + "<CURSOR>".chars().count())
            .context("Error getting rope slice")?;
          Prompt::ContextAndCode(ContextAndCodePrompt {
            context: "".to_string(),
            code: rope_slice.to_string(),
            selected_text: None,
          })
        } else {
          let start = cursor_index
            .saturating_sub(tokens_to_estimated_characters(params.max_context));
          let rope_slice = rope
            .get_slice(start..cursor_index)
            .context("Error getting rope slice")?;
          Prompt::ContextAndCode(ContextAndCodePrompt {
            context: "".to_string(),
            code: rope_slice.to_string(),
            selected_text: None,
          })
        }
      }
      PromptType::FIM => {
        let max_length = tokens_to_estimated_characters(params.max_context);
        let start = cursor_index.saturating_sub(max_length / 2);
        let end = rope
          .len_chars()
          .min(cursor_index + (max_length - (cursor_index - start)));
        let prefix = rope
          .get_slice(start..cursor_index)
          .context("Error getting rope slice")?;
        let suffix = rope
          .get_slice(cursor_index..end)
          .context("Error getting rope slice")?;
        Prompt::FIM(FIMPrompt {
          prompt: prefix.to_string(),
          suffix: suffix.to_string(),
        })
      }
    })
  }

  pub(crate) fn file_map(&self) -> &RwLock<HashMap<String, File>> {
    &self.file_map
  }

  pub(crate) fn contains_file(&self, uri: &str) -> bool {
    self.file_map.read().contains_key(uri)
  }

  pub(crate) fn position_to_byte(
    &self,
    position: &TextDocumentPositionParams,
  ) -> anyhow::Result<usize> {
    let file_map = self.file_map.read();
    let uri = position.text_document.uri.to_string();
    let file = file_map.get(&uri).with_context(|| {
      format!("trying to get file that does not exist {uri}")
    })?;
    let line_char_index = file
      .rope
      .try_line_to_char(position.position.line as usize)?;
    Ok(file.rope.try_char_to_byte(
      line_char_index + position.position.character as usize,
    )?)
  }
}

mod backend;
#[cfg(test)]
mod tests;
