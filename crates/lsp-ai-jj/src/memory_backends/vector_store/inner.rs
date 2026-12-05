use super::*;

impl VectorStoreInner {
  pub(super) fn new(data_type: VectorDataType) -> Self {
    Self {
      data_type,
      store: IndexMap::default(),
    }
  }

  pub(super) fn sync_file_chunks(
    &mut self,
    uri: &str,
    chunks_to_upsert: Vec<StoredChunkUpsert>,
    limit_chunks: Option<usize>,
  ) -> anyhow::Result<()> {
    match self.store.get_mut(uri) {
      Some(chunks) => {
        for chunk in chunks_to_upsert.into_iter() {
          match (chunk.index, chunk.vec, chunk.text) {
            // If we supply the index, we are editing the chunk
            (Some(index), None, None) => chunks[index].range = chunk.range,
            (Some(index), Some(vec), Some(text)) => {
              chunks[index] = StoredChunk::new(
                uri.to_string(),
                StoredChunkVec::new(self.data_type, vec),
                text,
                chunk.range,
              )
            }
            // If we don't supply the index, push the chunk on the end
            (None, Some(vec), Some(text)) => chunks.push(StoredChunk::new(
              uri.to_string(),
              StoredChunkVec::new(self.data_type, vec),
              text,
              chunk.range,
            )),
            _ => {
              anyhow::bail!(
                "malformed StoredChunkUpsert - upsert must have index or vec and text"
              )
            }
          }
        }
        if let Some(size) = limit_chunks {
          chunks.truncate(size)
        }
      }
      None => {
        let chunks: anyhow::Result<Vec<StoredChunk>> = chunks_to_upsert
          .into_iter()
          .map(|c| {
            Ok(StoredChunk::new(
              uri.to_string(),
              StoredChunkVec::new(
                self.data_type,
                c.vec
                  .context("the vec for new StoredChunks cannot be empty")?,
              ),
              c.text
                .context("the text for new StoredChunks cannot be empty")?,
              c.range,
            ))
          })
          .collect();
        self.store.insert(uri.to_string(), chunks?);
      }
    }
    Ok(())
  }

  pub(super) fn rename_file(
    &mut self,
    old_uri: &str,
    new_uri: &str,
  ) -> anyhow::Result<()> {
    let old_chunks = self
      .store
      .swap_remove(old_uri)
      .with_context(|| format!("cannot rename non-existing file: {old_uri}"))?;
    self.store.insert(new_uri.to_string(), old_chunks);
    Ok(())
  }

  pub(super) fn search(
    &self,
    limit: usize,
    rerank_top_k: Option<usize>,
    embedding: Vec<f32>,
    current_uri: &str,
    current_byte: usize,
  ) -> anyhow::Result<Vec<String>> {
    let scv_embedding = StoredChunkVec::new(self.data_type, embedding.clone());
    let find_limit = match rerank_top_k {
      Some(rerank) => rerank,
      None => limit,
    };
    let results: anyhow::Result<Vec<BTreeMap<_, _>>> = self
      .store
      .par_values()
      .try_fold_with(BTreeMap::new(), |mut acc, chunks| {
        for chunk in chunks {
          let score = match (&chunk.vec, &scv_embedding) {
            (StoredChunkVec::F32(vec1), StoredChunkVec::F32(vec2)) => {
              #[cfg(feature = "simsimd")]
              {
                OrderedFloat(SpatialSimilarity::dot(vec1, vec2).context(
                  "vector length mismatch when taking the dot product",
                )? as f32)
              }
              #[cfg(not(feature = "simsimd"))]
              {
                OrderedFloat(dot_product(&vec1, &vec2))
              }
            }
            (StoredChunkVec::Binary(vec1), StoredChunkVec::Binary(vec2)) => {
              #[cfg(feature = "simsimd")]
              {
                OrderedFloat(
                  embedding.len() as f32
                    - BinarySimilarity::hamming(vec1, vec2).context(
                      "vector length mismatch when taking the hamming distance",
                    )? as f32,
                )
              }
              #[cfg(not(feature = "simsimd"))]
              {
                OrderedFloat(
                  (embedding.len() - hamming_distance(&vec1, &vec2)) as f32,
                )
              }
            }
            _ => anyhow::bail!("mismatch between vector data types in search"),
          };
          if acc.is_empty() {
            acc.insert(score, chunk);
          } else if acc.first_key_value().unwrap().0 < &score {
            // We want to get limit + 1 here in case the limit is 1 and then we filter the chunk out later
            if acc.len() == find_limit + 1 {
              acc.pop_first();
            }
            acc.insert(score, chunk);
          }
        }
        Ok(acc)
      })
      .collect();
    let mut top_results = BTreeMap::new();
    for result in results? {
      for (sub_result_score, sub_result_chunk) in result {
        let sub_result_score = if rerank_top_k.is_some() {
          match &sub_result_chunk.vec {
            StoredChunkVec::Binary(b) => {
              // Convert binary vector to f32 vec
              let mut b_f32 = vec![];
              for byte in b {
                for i in 0..8 {
                  let x = byte >> (8 - i) & 1;
                  b_f32.push(x as f32);
                }
              }
              b_f32.truncate(embedding.len());
              #[cfg(feature = "simsimd")]
              {
                OrderedFloat(
                                    SpatialSimilarity::dot(&b_f32, &embedding)
                                        .context("mismatch in vector length when taking the dot product when re-ranking")?
                                        as f32,
                                )
              }
              #[cfg(not(feature = "simsimd"))]
              {
                OrderedFloat(dot_product(&b_f32, &embedding) as f32)
              }
            }
            StoredChunkVec::F32(_) => {
              warn!(
                "Not reranking in vector_store because vectors are not binary"
              );
              sub_result_score
            }
          }
        } else {
          sub_result_score
        };

        // Filter out chunks that are in the current chunk
        if sub_result_chunk.uri == current_uri
          && sub_result_chunk.range.start_byte <= current_byte
          && sub_result_chunk.range.end_byte >= current_byte
        {
          continue;
        }
        if top_results.is_empty() {
          top_results.insert(sub_result_score, sub_result_chunk);
        } else if top_results.first_key_value().unwrap().0 < &sub_result_score {
          if top_results.len() == limit {
            top_results.pop_first();
          }
          top_results.insert(sub_result_score, sub_result_chunk);
        }
      }
    }
    Ok(
      top_results
        .into_iter()
        .rev()
        .map(|(_, chunk)| chunk.text.to_string())
        .collect(),
    )
  }
}
