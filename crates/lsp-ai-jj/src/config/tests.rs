use super::*;
// For teesting use only
impl Config {
  pub(crate) fn default_with_file_store_without_models() -> Self {
    Self {
      config: ValidConfig {
        memory: ValidMemoryBackend::FileStore(FileStore { crawl: None }),
        models: HashMap::new(),
        completion: None,
        actions: vec![],
        chats: vec![],
      },
      client_params: ValidClientParams { root_uri: None },
    }
  }

  pub(crate) fn default_with_vector_store(vector_store: VectorStore) -> Self {
    Self {
      config: ValidConfig {
        memory: ValidMemoryBackend::VectorStore(vector_store),
        models: HashMap::new(),
        completion: None,
        actions: vec![],
        chats: vec![],
      },
      client_params: ValidClientParams { root_uri: None },
    }
  }
}

  use serde_json::json;

  #[test]
  fn ollama_config() {
    let args = json!({
        "initializationOptions": {
            "memory": {
                "file_store": {}
            },
            "models": {
                "model1": {
                    "type": "ollama",
                    "model": "llama3"
                }
            },
            "completion": {
                "model": "model1",
                "parameters": {
                    "max_context": 1024,
                    "options": {
                        "num_predict": 32
                    }
                },
                "post_process": {
                    "remove_duplicate_start": true,
                    "remove_duplicate_end": true,
                }
            }
        }
    });
    Config::new(args).unwrap();
  }

  #[test]
  fn open_ai_config() {
    let args = json!({
        "initializationOptions": {
            "memory": {
                "file_store": {}
            },
            "models": {
                "model1": {
                    "type": "open_ai",
                    "completions_endpoint": "https://api.fireworks.ai/inference/v1/completions",
                    "model": "accounts/fireworks/models/llama-v2-34b-code",
                    "auth_token_env_var_name": "FIREWORKS_API_KEY",
                },
            },
            "completion": {
                "model": "model1",
                "parameters": {
                    "messages": [
                        {
                            "role": "system",
                            "content": "Test",
                        },
                        {
                            "role": "user",
                            "content": "Test {CONTEXT} - {CODE}"
                        }
                    ],
                    "max_new_tokens": 32,
                }
            }
        }
    });
    Config::new(args).unwrap();
  }

  #[test]
  fn gemini_config() {
    let args = json!({
        "initializationOptions": {
            "memory": {
                "file_store": {}
            },
            "models": {
                "model1": {
                    "type": "gemini",
                    "completions_endpoint": "https://generativelanguage.googleapis.com/v1beta/models/",
                    "model": "gemini-1.5-flash-latest",
                    "auth_token_env_var_name": "GEMINI_API_KEY",
                },
            },
            "completion": {
                "model": "model1",
                "parameters": {
                    "systemInstruction": {
                        "role": "system",
                        "parts": [{
                            "text": "TEST system instruction"
                        }]
                    },
                    "generationConfig": {
                        "maxOutputTokens": 10
                    },
                    "contents": [
                      {
                        "role": "user",
                        "parts":[{
                         "text": "TEST - {CONTEXT} and {CODE}"}]
                        }
                     ]
                }
            }
        }
    });
    Config::new(args).unwrap();
  }

  #[test]
  fn anthropic_config() {
    let args = json!({
        "initializationOptions": {
            "memory": {
                "file_store": {}
            },
            "models": {
                "model1": {
                    "type": "anthropic",
                    "completions_endpoint": "https://api.anthropic.com/v1/messages",
                    "model": "claude-3-haiku-20240307",
                    "auth_token_env_var_name": "ANTHROPIC_API_KEY",
                },
            },
            "completion": {
                "model": "model1",
                "parameters": {
                    "system": "Test",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Test {CONTEXT} - {CODE}"
                        }
                    ],
                    "max_new_tokens": 32,
                }
            }
        }
    });
    Config::new(args).unwrap();
  }
