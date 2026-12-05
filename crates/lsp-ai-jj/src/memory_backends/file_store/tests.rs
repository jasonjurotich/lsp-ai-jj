use super::*;

// For testing use only
impl FileStore {
  pub(crate) fn default_with_filler_file() -> anyhow::Result<Self> {
    let config = Config::default_with_file_store_without_models();
    let file_store_config =
      if let config::ValidMemoryBackend::FileStore(file_store_config) =
        config.config.memory.clone()
      {
        file_store_config
      } else {
        anyhow::bail!("requires a file_store_config")
      };
    let f = FileStore::new(file_store_config, config)?;

    let uri = "file:///filler.py";
    let text = r#"# Multiplies two numbers
def multiply_two_numbers(x, y):
    return

# A singular test
assert multiply_two_numbers(2, 3) == 6
"#;
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: lsp_types::TextDocumentItem {
        uri: lsp_types::Uri::from_str(uri).unwrap(),
        language_id: "filler".to_string(),
        version: 0,
        text: text.to_string(),
      },
    };
    f.opened_text_document(params)?;

    Ok(f)
  }
}

  use lsp_types::{
    DidOpenTextDocumentParams, FileRename, Position, Range, RenameFilesParams,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem,
    VersionedTextDocumentIdentifier,
  };
  use serde_json::json;

  fn generate_base_file_store() -> anyhow::Result<FileStore> {
    let config = Config::default_with_file_store_without_models();
    let file_store_config =
      if let config::ValidMemoryBackend::FileStore(file_store_config) =
        config.config.memory.clone()
      {
        file_store_config
      } else {
        anyhow::bail!("requires a file_store_config")
      };
    FileStore::new(file_store_config, config)
  }

  fn generate_filler_text_document(
    uri: Option<&str>,
    text: Option<&str>,
  ) -> TextDocumentItem {
    let uri = uri.unwrap_or("file:///filler/");
    let text = text.unwrap_or("Here is the document body");
    TextDocumentItem {
      uri: lsp_types::Uri::from_str(uri).unwrap(),
      language_id: "filler".to_string(),
      version: 0,
      text: text.to_string(),
    }
  }

  #[test]
  fn can_open_document() -> anyhow::Result<()> {
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: generate_filler_text_document(None, None),
    };
    let file_store = generate_base_file_store()?;
    file_store.opened_text_document(params)?;
    let file = file_store
      .file_map
      .read()
      .get("file:///filler/")
      .unwrap()
      .clone();
    assert_eq!(file.rope.to_string(), "Here is the document body");
    Ok(())
  }

  #[test]
  fn can_rename_document() -> anyhow::Result<()> {
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: generate_filler_text_document(None, None),
    };
    let file_store = generate_base_file_store()?;
    file_store.opened_text_document(params)?;

    let params = RenameFilesParams {
      files: vec![FileRename {
        old_uri: "file:///filler/".to_string(),
        new_uri: "file:///filler2/".to_string(),
      }],
    };
    file_store.renamed_files(params)?;

    let file = file_store
      .file_map
      .read()
      .get("file:///filler2/")
      .unwrap()
      .clone();
    assert_eq!(file.rope.to_string(), "Here is the document body");
    Ok(())
  }

  #[test]
  fn can_change_document() -> anyhow::Result<()> {
    let text_document = generate_filler_text_document(None, None);

    let params = DidOpenTextDocumentParams {
      text_document: text_document.clone(),
    };
    let file_store = generate_base_file_store()?;
    file_store.opened_text_document(params)?;

    let params = lsp_types::DidChangeTextDocumentParams {
      text_document: VersionedTextDocumentIdentifier {
        uri: text_document.uri.clone(),
        version: 1,
      },
      content_changes: vec![TextDocumentContentChangeEvent {
        range: Some(Range {
          start: Position {
            line: 0,
            character: 1,
          },
          end: Position {
            line: 0,
            character: 3,
          },
        }),
        range_length: None,
        text: "a".to_string(),
      }],
    };
    file_store.changed_text_document(params)?;
    let file = file_store
      .file_map
      .read()
      .get("file:///filler/")
      .unwrap()
      .clone();
    assert_eq!(file.rope.to_string(), "Hae is the document body");

    let params = lsp_types::DidChangeTextDocumentParams {
      text_document: VersionedTextDocumentIdentifier {
        uri: text_document.uri,
        version: 1,
      },
      content_changes: vec![TextDocumentContentChangeEvent {
        range: None,
        range_length: None,
        text: "abc".to_string(),
      }],
    };
    file_store.changed_text_document(params)?;
    let file = file_store
      .file_map
      .read()
      .get("file:///filler/")
      .unwrap()
      .clone();
    assert_eq!(file.rope.to_string(), "abc");

    Ok(())
  }

  #[tokio::test]
  async fn can_build_prompt() -> anyhow::Result<()> {
    let text_document = generate_filler_text_document(
      None,
      Some(
        r#"Document Top
    Here is a more complicated document

    Some text

    The end with a trailing new line
    "#,
      ),
    );

    // Test basic completion
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: text_document.clone(),
    };
    let file_store = generate_base_file_store()?;
    file_store.opened_text_document(params)?;

    let prompt = file_store
      .build_prompt(
        &TextDocumentPositionParams {
          text_document: TextDocumentIdentifier {
            uri: text_document.uri.clone(),
          },
          position: Position {
            line: 0,
            character: 10,
          },
        },
        PromptType::ContextAndCode,
        &json!({}),
      )
      .await?;
    let prompt: ContextAndCodePrompt = prompt.try_into()?;
    assert_eq!(prompt.context, "");
    assert_eq!("Document T", prompt.code);

    // Test FIM
    let prompt = file_store
      .build_prompt(
        &TextDocumentPositionParams {
          text_document: TextDocumentIdentifier {
            uri: text_document.uri.clone(),
          },
          position: Position {
            line: 0,
            character: 10,
          },
        },
        PromptType::FIM,
        &json!({}),
      )
      .await?;
    let prompt: FIMPrompt = prompt.try_into()?;
    assert_eq!(prompt.prompt, r#"Document T"#);
    assert_eq!(
      prompt.suffix,
      r#"op
    Here is a more complicated document

    Some text

    The end with a trailing new line
    "#
    );

    // Test chat
    let prompt = file_store
      .build_prompt(
        &TextDocumentPositionParams {
          text_document: TextDocumentIdentifier {
            uri: text_document.uri.clone(),
          },
          position: Position {
            line: 0,
            character: 10,
          },
        },
        PromptType::ContextAndCode,
        &json!({
            "messages": []
        }),
      )
      .await?;
    let prompt: ContextAndCodePrompt = prompt.try_into()?;
    assert_eq!(prompt.context, "");
    let text = r#"Document T<CURSOR>op
    Here is a more complicated document

    Some text

    The end with a trailing new line
    "#
    .to_string();
    assert_eq!(text, prompt.code);

    // Test multi-file
    let text_document2 = generate_filler_text_document(
      Some("file:///filler2"),
      Some(
        r#"Document Top2
    Here is a more complicated document

    Some text

    The end with a trailing new line
    "#,
      ),
    );
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: text_document2.clone(),
    };
    file_store.opened_text_document(params)?;

    let prompt = file_store
      .build_prompt(
        &TextDocumentPositionParams {
          text_document: TextDocumentIdentifier {
            uri: text_document.uri.clone(),
          },
          position: Position {
            line: 0,
            character: 10,
          },
        },
        PromptType::ContextAndCode,
        &json!({}),
      )
      .await?;
    let prompt: ContextAndCodePrompt = prompt.try_into()?;
    assert_eq!(prompt.context, "");
    assert_eq!(format!("{}\nDocument T", text_document2.text), prompt.code);

    Ok(())
  }

  #[tokio::test]
  async fn test_document_cursor_placement_corner_cases() -> anyhow::Result<()> {
    let text_document = generate_filler_text_document(None, Some("test\n"));
    let params = lsp_types::DidOpenTextDocumentParams {
      text_document: text_document.clone(),
    };
    let file_store = generate_base_file_store()?;
    file_store.opened_text_document(params)?;

    // Test chat
    let prompt = file_store
      .build_prompt(
        &TextDocumentPositionParams {
          text_document: TextDocumentIdentifier {
            uri: text_document.uri.clone(),
          },
          position: Position {
            line: 1,
            character: 0,
          },
        },
        PromptType::ContextAndCode,
        &json!({"messages": []}),
      )
      .await?;
    let prompt: ContextAndCodePrompt = prompt.try_into()?;
    assert_eq!(prompt.context, "");
    let text = r#"test
<CURSOR>"#
      .to_string();
    assert_eq!(text, prompt.code);

    Ok(())
  }

  #[test]
  fn test_file_store_tree_sitter() -> anyhow::Result<()> {
    let config = Config::default_with_file_store_without_models();
    let file_store_config =
      if let config::ValidMemoryBackend::FileStore(file_store_config) =
        config.config.memory.clone()
      {
        file_store_config
      } else {
        anyhow::bail!("requires a file_store_config")
      };
    let params = AdditionalFileStoreParams { build_tree: true };
    let file_store =
      FileStore::new_with_params(file_store_config, config, params)?;

    let uri = "file:///filler/test.rs";
    let text = r#"#[derive(Debug)]
struct Rectangle {
    width: u32,
    height: u32,
}

impl Rectangle {
    fn area(&self) -> u32 {

    }
}

fn main() {
    let rect1 = Rectangle {
        width: 30,
        height: 50,
    };

    println!(
        "The area of the rectangle is {} square pixels.",
        rect1.area()
    );
}"#;
    let text_document = TextDocumentItem {
      uri: lsp_types::Uri::from_str(uri).unwrap(),
      language_id: "".to_string(),
      version: 0,
      text: text.to_string(),
    };
    let params = DidOpenTextDocumentParams {
      text_document: text_document.clone(),
    };

    file_store.opened_text_document(params)?;

    // Test insert
    let params = lsp_types::DidChangeTextDocumentParams {
      text_document: VersionedTextDocumentIdentifier {
        uri: text_document.uri.clone(),
        version: 1,
      },
      content_changes: vec![TextDocumentContentChangeEvent {
        range: Some(Range {
          start: Position {
            line: 8,
            character: 0,
          },
          end: Position {
            line: 8,
            character: 0,
          },
        }),
        range_length: None,
        text: "        self.width * self.height".to_string(),
      }],
    };
    file_store.changed_text_document(params)?;
    let file = file_store.file_map.read().get(uri).unwrap().clone();
    assert_eq!(file.tree.unwrap().root_node().to_sexp(), "(source_file (attribute_item (attribute (identifier) arguments: (token_tree (identifier)))) (struct_item name: (type_identifier) body: (field_declaration_list (field_declaration name: (field_identifier) type: (primitive_type)) (field_declaration name: (field_identifier) type: (primitive_type)))) (impl_item type: (type_identifier) body: (declaration_list (function_item name: (identifier) parameters: (parameters (self_parameter (self))) return_type: (primitive_type) body: (block (binary_expression left: (field_expression value: (self) field: (field_identifier)) right: (field_expression value: (self) field: (field_identifier))))))) (function_item name: (identifier) parameters: (parameters) body: (block (let_declaration pattern: (identifier) value: (struct_expression name: (type_identifier) body: (field_initializer_list (field_initializer field: (field_identifier) value: (integer_literal)) (field_initializer field: (field_identifier) value: (integer_literal))))) (expression_statement (macro_invocation macro: (identifier) (token_tree (string_literal (string_content)) (identifier) (identifier) (token_tree)))))))");

    // Test delete
    let params = lsp_types::DidChangeTextDocumentParams {
      text_document: VersionedTextDocumentIdentifier {
        uri: text_document.uri.clone(),
        version: 1,
      },
      content_changes: vec![TextDocumentContentChangeEvent {
        range: Some(Range {
          start: Position {
            line: 0,
            character: 0,
          },
          end: Position {
            line: 12,
            character: 0,
          },
        }),
        range_length: None,
        text: "".to_string(),
      }],
    };
    file_store.changed_text_document(params)?;
    let file = file_store.file_map.read().get(uri).unwrap().clone();
    assert_eq!(file.tree.unwrap().root_node().to_sexp(), "(source_file (function_item name: (identifier) parameters: (parameters) body: (block (let_declaration pattern: (identifier) value: (struct_expression name: (type_identifier) body: (field_initializer_list (field_initializer field: (field_identifier) value: (integer_literal)) (field_initializer field: (field_identifier) value: (integer_literal))))) (expression_statement (macro_invocation macro: (identifier) (token_tree (string_literal (string_content)) (identifier) (identifier) (token_tree)))))))");

    // Test replace
    let params = lsp_types::DidChangeTextDocumentParams {
      text_document: VersionedTextDocumentIdentifier {
        uri: text_document.uri,
        version: 1,
      },
      content_changes: vec![TextDocumentContentChangeEvent {
        range: None,
        range_length: None,
        text: "fn main() {}".to_string(),
      }],
    };
    file_store.changed_text_document(params)?;
    let file = file_store.file_map.read().get(uri).unwrap().clone();
    assert_eq!(file.tree.unwrap().root_node().to_sexp(), "(source_file (function_item name: (identifier) parameters: (parameters) body: (block)))");

    Ok(())
  }
