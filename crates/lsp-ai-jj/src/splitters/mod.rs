use serde::Serialize;
use tracing::warn;

use crate::{config::ValidSplitter, memory_backends::file_store::File};

pub mod text_splitter;

#[derive(Debug, Serialize)]
pub(crate) struct ByteRange {
  pub(crate) start_byte: usize,
  pub(crate) end_byte: usize,
}

impl ByteRange {
  pub(crate) fn new(start_byte: usize, end_byte: usize) -> Self {
    Self {
      start_byte,
      end_byte,
    }
  }
}

#[derive(Serialize)]
pub(crate) struct Chunk {
  pub(crate) text: String,
  pub(crate) range: ByteRange,
}

impl Chunk {
  fn new(text: String, range: ByteRange) -> Self {
    Self { text, range }
  }
}

pub(crate) trait Splitter {
  fn split(&self, uri: &str, file: &File) -> Vec<Chunk>;
  fn split_file_contents(&self, uri: &str, contents: &str) -> Vec<Chunk>;
  fn chunk_size(&self) -> usize;
}

impl TryFrom<ValidSplitter> for Box<dyn Splitter + Send + Sync> {
  type Error = anyhow::Error;

  fn try_from(value: ValidSplitter) -> Result<Self, Self::Error> {
    match value {
      ValidSplitter::TreeSitter(config) => {
        warn!(
          "splitter type `tree_sitter` is no longer available (tree-sitter is \
           C code, removed under the Rust-only rule); using the pure-Rust \
           text/markdown splitter instead (chunk_size {}, chunk_overlap {}). \
           Set `type = \"text_splitter\"` to silence this.",
          config.chunk_size, config.chunk_overlap
        );
        Ok(Box::new(text_splitter::TextSplitter::new(
          config.chunk_size,
          config.chunk_overlap,
        )?))
      }
      ValidSplitter::TextSplitter(config) => {
        Ok(Box::new(text_splitter::TextSplitter::new(
          config.chunk_size,
          config.chunk_overlap,
        )?))
      }
    }
  }
}

#[cfg(test)]
mod tests;
