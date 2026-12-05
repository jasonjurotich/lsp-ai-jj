//! Pure-Rust splitting: Markdown files go through `MarkdownSplitter` (it
//! keeps headings, lists and code blocks together), everything else through
//! `TextSplitter` (paragraphs, then lines, then sentences, then words).

use anyhow::Context;
use text_splitter::{ChunkConfig, MarkdownSplitter};

use crate::memory_backends::file_store::File;

use super::{ByteRange, Chunk, Splitter};

pub(crate) struct TextSplitter {
  chunk_size: usize,
  text: text_splitter::TextSplitter<text_splitter::Characters>,
  markdown: MarkdownSplitter<text_splitter::Characters>,
}

impl TextSplitter {
  pub(crate) fn new(
    chunk_size: usize,
    chunk_overlap: usize,
  ) -> anyhow::Result<Self> {
    // ChunkConfig is not Clone, so each splitter gets its own.
    let chunk_config = || {
      ChunkConfig::new(chunk_size)
        .with_overlap(chunk_overlap)
        .with_context(|| {
          format!(
            "invalid splitter config: chunk_overlap {chunk_overlap} must be \
             smaller than chunk_size {chunk_size}"
          )
        })
    };
    Ok(Self {
      chunk_size,
      text: text_splitter::TextSplitter::new(chunk_config()?),
      markdown: MarkdownSplitter::new(chunk_config()?),
    })
  }
}

fn is_markdown(uri: &str) -> bool {
  let lower = uri.to_ascii_lowercase();
  lower.ends_with(".md") || lower.ends_with(".markdown")
}

fn to_chunks<'a>(
  indices: impl Iterator<Item = (usize, &'a str)>,
) -> Vec<Chunk> {
  indices
    .map(|(start_byte, text)| {
      Chunk::new(
        text.to_string(),
        ByteRange::new(start_byte, start_byte + text.len()),
      )
    })
    .collect()
}

impl Splitter for TextSplitter {
  fn split(&self, uri: &str, file: &File) -> Vec<Chunk> {
    self.split_file_contents(uri, &file.rope().to_string())
  }

  fn split_file_contents(&self, uri: &str, contents: &str) -> Vec<Chunk> {
    if is_markdown(uri) {
      to_chunks(self.markdown.chunk_indices(contents))
    } else {
      to_chunks(self.text.chunk_indices(contents))
    }
  }

  fn chunk_size(&self) -> usize {
    self.chunk_size
  }
}
