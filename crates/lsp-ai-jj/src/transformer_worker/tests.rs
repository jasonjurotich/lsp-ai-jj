  use super::*;
  use crate::memory_backends::{
    file_store::FileStore, ContextAndCodePrompt, FIMPrompt, MemoryBackend,
  };
  use serde_json::json;
  use std::{sync::mpsc, thread};

  #[tokio::test]
  async fn test_do_completion() -> anyhow::Result<()> {
    let (memory_tx, memory_rx) = mpsc::channel();
    let memory_backend: Box<dyn MemoryBackend + Send + Sync> =
      Box::new(FileStore::default_with_filler_file()?);
    thread::spawn(move || memory_worker::run(memory_backend, memory_rx));

    let transformer_backend: Box<dyn TransformerBackend + Send + Sync> =
      config::ValidModel::Ollama(serde_json::from_value(
        json!({"model": "deepseek-coder:1.3b-base"}),
      )?)
      .try_into()?;
    let completion_request = CompletionRequest::new(
      serde_json::from_value(json!(0))?,
      serde_json::from_value(json!({
          "position": {"character":10, "line":2},
          "textDocument": {
              "uri": "file:///filler.py"
          }
      }))?,
    );
    let mut config = config::Config::default_with_file_store_without_models();
    config.config.completion = Some(serde_json::from_value(json!({
        "model": "model1",
        "parameters": {
            "options": {
                "temperature": 0
            }
        }
    }))?);

    let result = do_completion(
      &transformer_backend,
      memory_tx,
      &completion_request,
      &config,
    )
    .await?;

    assert_eq!(
      " x * y",
      result.result.clone().unwrap()["items"][0]["textEdit"]["newText"]
        .as_str()
        .unwrap()
    );
    assert_eq!(
      "    return",
      result.result.unwrap()["items"][0]["filterText"]
        .as_str()
        .unwrap()
    );

    Ok(())
  }

  #[tokio::test]
  async fn test_do_generate() -> anyhow::Result<()> {
    let (memory_tx, memory_rx) = mpsc::channel();
    let memory_backend: Box<dyn MemoryBackend + Send + Sync> =
      Box::new(FileStore::default_with_filler_file()?);
    thread::spawn(move || memory_worker::run(memory_backend, memory_rx));

    let transformer_backend: Box<dyn TransformerBackend + Send + Sync> =
      config::ValidModel::Ollama(serde_json::from_value(
        json!({"model": "deepseek-coder:1.3b-base"}),
      )?)
      .try_into()?;

    let config_json = json!({
        "config": { // Assuming top-level 'config' key holds LspAiConfig
            "models": {
                 "model1": { // Matches the model name used in GenerationParams below
                     "type": "ollama", // Type needed for ValidModel enum deserialization
                     // Include specific fields expected by config::Ollama struct
                     "model": "deepseek-coder:1.3b-base"
                     // Add other required ollama fields here if needed
                 }
            },
            "memory": { "file_store": {} } // Minimal valid memory config
            // Add defaults/empty values for other required fields in LspAiConfig
            // e.g., "completion": null, "actions": [], "chat": []
        }
        // Add other top-level fields for Config if any exist
    });
    // Create the Config instance using its constructor

    let app_config = Config::new(config_json)?;
    let generation_request = GenerationRequest::new(
      serde_json::from_value(json!(0))?,
      serde_json::from_value(json!({
          "position": {"character":10, "line":2},
          "textDocument": {
              "uri": "file:///filler.py"
          },
          "model": "model1",
          "parameters": {
              "options": {
                  "temperature": 0
              }
          }
      }))?,
    );

    let result = do_generate(
      &transformer_backend,
      memory_tx,
      &generation_request,
      &app_config,
    )
    .await?;

    assert_eq!(
      " x * y",
      result.result.unwrap()["generatedText"].as_str().unwrap()
    );

    Ok(())
  }

  #[test]
  fn test_post_process_fim() {
    let config = config::PostProcess::default();

    let prompt = Prompt::FIM(FIMPrompt {
      prompt: "test 1234 ".to_string(),
      suffix: "ttabc".to_string(),
    });
    let response = "4 zz tta".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "zz ");

    let prompt = Prompt::FIM(FIMPrompt {
      prompt: "test".to_string(),
      suffix: "test".to_string(),
    });
    let response = "zzzz".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "zzzz");
  }

  #[test]
  fn test_post_process_context_and_code() {
    let config = config::PostProcess::default();

    let prompt = Prompt::ContextAndCode(ContextAndCodePrompt {
      context: "".to_string(),
      code: "tt ".to_string(),
      selected_text: None,
    });
    let response = "tt abc".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "abc");

    let prompt = Prompt::ContextAndCode(ContextAndCodePrompt {
      context: "".to_string(),
      code: "ff".to_string(),
      selected_text: None,
    });
    let response = "zz".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "zz");

    let prompt = Prompt::ContextAndCode(ContextAndCodePrompt {
      context: "".to_string(),
      code: "tt <CURSOR> tt".to_string(),
      selected_text: None,
    });
    let response = "tt abc tt".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "abc");

    let prompt = Prompt::ContextAndCode(ContextAndCodePrompt {
      context: "".to_string(),
      code: "d<CURSOR>d".to_string(),
      selected_text: None,
    });
    let response = "zz".to_string();
    let new_response =
      post_process_response(response.clone(), &prompt, &config);
    assert_eq!(new_response, "zz");
  }
