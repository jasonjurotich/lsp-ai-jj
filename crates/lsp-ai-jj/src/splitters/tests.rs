use serde_json::json;

use super::{Splitter, text_splitter::TextSplitter};
use crate::config::ValidSplitter;

fn build(value: serde_json::Value) -> Box<dyn Splitter + Send + Sync> {
  let config: ValidSplitter =
    serde_json::from_value(value).expect("splitter config parses");
  config.try_into().expect("splitter builds")
}

#[test]
fn tree_sitter_config_maps_to_pure_rust_splitter() {
  let splitter =
    build(json!({"type": "tree_sitter", "chunk_size": 40, "chunk_overlap": 5}));
  assert_eq!(splitter.chunk_size(), 40);
  let contents = "fn main() {\n  println!(\"hi\");\n}\n\nfn other() {}\n";
  let chunks = splitter.split_file_contents("file:///a.rs", contents);
  assert!(!chunks.is_empty());
  for chunk in &chunks {
    assert!(chunk.text.chars().count() <= 40);
    assert_eq!(
      &contents[chunk.range.start_byte..chunk.range.end_byte],
      chunk.text
    );
  }
}

#[test]
fn default_splitter_is_text_splitter() {
  let splitter: Box<dyn Splitter + Send + Sync> =
    ValidSplitter::default().try_into().expect("default builds");
  assert_eq!(splitter.chunk_size(), 1500);
}

#[test]
fn markdown_uses_markdown_boundaries() {
  let splitter = TextSplitter::new(30, 0).expect("valid config");
  let contents = "# Title\n\nSome text here.\n\n## Next\n\nMore text.\n";
  let chunks = splitter.split_file_contents("file:///README.md", contents);
  assert!(chunks.len() >= 2);
  assert!(chunks[0].text.starts_with("# Title"));
  assert!(chunks.iter().any(|c| c.text.starts_with("## Next")));
}

#[test]
fn overlap_not_smaller_than_size_is_an_error() {
  assert!(TextSplitter::new(10, 10).is_err());
}
