use super::*;

impl VectorStore {
  pub(crate) fn new(
    mut vector_store_config: config::VectorStore,
    config: Config,
  ) -> anyhow::Result<Self> {
    let crawl = vector_store_config
      .crawl
      .take()
      .map(|x| Arc::new(Mutex::new(Crawl::new(x, config.clone()))));
    let splitter: Arc<Box<dyn Splitter + Send + Sync>> =
      Arc::new(vector_store_config.splitter.clone().try_into()?);
    let embedding_model: Arc<Box<dyn EmbeddingModel + Send + Sync>> =
      Arc::new(vector_store_config.embedding_model.try_into()?);
    let file_store = Arc::new(FileStore::new_with_params(
      config::FileStore::new_without_crawl(),
      config.clone(),
      AdditionalFileStoreParams::new(splitter.does_use_tree_sitter()),
    )?);
    let vector_store = Arc::new(RwLock::new(VectorStoreInner::new(
      vector_store_config.data_type,
    )));

    // Debounce document changes to reduce the number of embeddings we perform
    let (debounce_tx, debounce_rx) = mpsc::channel::<String>();
    let task_embedding_model = embedding_model.clone();
    let task_vector_store = vector_store.clone();
    let task_file_store = file_store.clone();
    let task_splitter = splitter.clone();
    let task_root_uri = config.client_params.root_uri.clone();
    TOKIO_RUNTIME.spawn(async move {
      let duration = Duration::from_millis(500);
      let mut file_uris = Vec::new();
      loop {
        time::sleep(duration).await;
        let new_uris: Vec<String> = debounce_rx.try_iter().collect();
        if !new_uris.is_empty() {
          for uri in new_uris {
            if !file_uris.iter().any(|p| *p == uri) {
              file_uris.push(uri);
            }
          }
        } else {
          if file_uris.is_empty() {
            continue;
          }

          for uri in file_uris {
            let chunks = {
              let file_map = task_file_store.file_map().read();
              let file = match file_map
                .get(&uri)
                .context("file not found for debounced embedding")
              {
                Ok(file) => file,
                Err(e) => {
                  error!("{e:?}");
                  continue;
                }
              };
              task_splitter.split(file)
            };
            let chunks_size = chunks.len();

            // This is not as efficient as it could be, but it is ok for now
            // We may want a better system than string comparing constantly
            let chunks_to_upsert =
              match task_vector_store.read().store.get(&uri) {
                Some(existing_chunks) => {
                  let mut chunks_to_upsert = vec![];
                  for (i, chunk) in chunks.into_iter().enumerate() {
                    if let Some(existing_chunk) = existing_chunks.get(i) {
                      // Edit chunk start and end byte
                      let has_chunk_changed = chunk.text != existing_chunk.text;
                      if !has_chunk_changed {
                        if chunk.range.start_byte
                          != existing_chunk.range.start_byte
                          || chunk.range.end_byte
                            != existing_chunk.range.end_byte
                        {
                          chunks_to_upsert.push(StoredChunkUpsert::new(
                            chunk.range,
                            Some(i),
                            None,
                            None,
                          ));
                        }
                      } else {
                        chunks_to_upsert.push(StoredChunkUpsert::new(
                          chunk.range,
                          Some(i),
                          None,
                          Some(format_file_chunk(
                            &uri,
                            &chunk.text,
                            task_root_uri.as_deref(),
                          )),
                        ));
                      }
                    } else {
                      chunks_to_upsert.push(StoredChunkUpsert::new(
                        chunk.range,
                        None,
                        None,
                        Some(format_file_chunk(
                          &uri,
                          &chunk.text,
                          task_root_uri.as_deref(),
                        )),
                      ));
                    }
                  }
                  chunks_to_upsert
                }
                None => chunks
                  .into_iter()
                  .map(|chunk| {
                    StoredChunkUpsert::new(
                      chunk.range,
                      None,
                      None,
                      Some(format_file_chunk(
                        &uri,
                        &chunk.text,
                        task_root_uri.as_deref(),
                      )),
                    )
                  })
                  .collect(),
              };
            // Embed all chunks with text
            match task_embedding_model
              .embed(
                chunks_to_upsert
                  .iter()
                  .filter(|c| c.text.is_some())
                  .map(|c| c.text.as_ref().unwrap().as_str())
                  .collect(),
                EmbeddingPurpose::Storage,
              )
              .await
            {
              Ok(mut embeddings) => {
                let chunks_to_upsert: Vec<StoredChunkUpsert> = chunks_to_upsert
                  .into_iter()
                  .map(|mut c| {
                    if c.text.is_some() {
                      c.vec = Some(embeddings.remove(0))
                    }
                    c
                  })
                  .collect();
                if let Err(e) = task_vector_store.write().sync_file_chunks(
                  &uri,
                  chunks_to_upsert,
                  Some(chunks_size),
                ) {
                  error!("{e:?}");
                }
              }
              Err(e) => {
                error!("{e:?}");
              }
            }
          }

          file_uris = vec![];
        }
      }
    });

    let s = Self {
      file_store,
      crawl,
      splitter,
      embedding_model,
      vector_store,
      config,
      debounce_tx,
    };
    if let Err(e) = s.maybe_do_crawl(None) {
      error!("{e:?}")
    }
    Ok(s)
  }

  pub(super) fn upsert_chunks(&self, uri: &str, chunks: Vec<Chunk>) {
    let task_uri = uri.to_string();
    let task_embedding_model = self.embedding_model.clone();
    let task_vector_store = self.vector_store.clone();
    let root_uri = self.config.client_params.root_uri.clone();
    TOKIO_RUNTIME.spawn(async move {
      match task_embedding_model
        .embed(
          chunks.iter().map(|c| c.text.as_str()).collect(),
          EmbeddingPurpose::Storage,
        )
        .await
      {
        Ok(embeddings) => {
          let embedded_chunks: Vec<StoredChunkUpsert> = chunks
            .into_iter()
            .zip(embeddings)
            .map(|(chunk, embedding)| {
              StoredChunkUpsert::new(
                chunk.range,
                None,
                Some(embedding),
                Some(format_file_chunk(
                  &task_uri,
                  &chunk.text,
                  root_uri.as_deref(),
                )),
              )
            })
            .collect();
          if let Err(e) = task_vector_store.write().sync_file_chunks(
            &task_uri,
            embedded_chunks,
            None,
          ) {
            error!("{e:?}");
          }
        }
        Err(e) => {
          error!("{e:?}");
        }
      }
    });
  }

  pub(super) fn maybe_do_crawl(
    &self,
    triggered_file: Option<String>,
  ) -> anyhow::Result<()> {
    if let Some(crawl) = &self.crawl {
      let mut total_bytes = 0;
      crawl
        .lock()
        .maybe_do_crawl(triggered_file, |config, path| {
          // Break if total bytes is over the max crawl memory
          if total_bytes as u64 >= config.max_crawl_memory {
            warn!("Ending crawl early due to `max_crawl_memory` restraint");
            return Ok(false);
          }

          // This means it has been opened before
          let uri = format!("file://{path}");
          if self.file_store.contains_file(&uri) {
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
          total_bytes += contents.len();

          // Store the file
          let chunks = self.splitter.split_file_contents(&uri, &contents);
          self.upsert_chunks(&uri, chunks);
          Ok(true)
        })?;
    }
    Ok(())
  }
}
