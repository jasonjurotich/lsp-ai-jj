use anyhow::Context;
use lsp_types::{
  DidChangeTextDocumentParams, DidOpenTextDocumentParams, Range,
  RenameFilesParams, TextDocumentIdentifier, TextDocumentPositionParams,
};
use ordered_float::OrderedFloat;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxBuildHasher;
use serde_json::Value;
use std::{
  collections::BTreeMap,
  io::Read,
  sync::{
    Arc,
    mpsc::{self, Sender},
  },
  time::Duration,
};
use tokio::time;
use tracing::{error, instrument, warn};

#[cfg(feature = "simsimd")]
use simsimd::{BinarySimilarity, SpatialSimilarity};

#[cfg(feature = "rayon")]
use rayon::iter::ParallelIterator;

use crate::{
  config::{self, Config, VectorDataType},
  crawl::Crawl,
  embedding_models::{EmbeddingModel, EmbeddingPurpose},
  memory_backends::MemoryRunParams,
  splitters::{ByteRange, Chunk, Splitter},
  utils::{TOKIO_RUNTIME, format_file_chunk, tokens_to_estimated_characters},
};

use super::{
  ContextAndCodePrompt, FIMPrompt, MemoryBackend, Prompt, PromptType,
  file_store::{AdditionalFileStoreParams, FileStore},
};

type IndexMap<K, V> = indexmap::IndexMap<K, V, FxBuildHasher>;

#[cfg(not(feature = "simsimd"))]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
  a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(not(feature = "simsimd"))]
fn hamming_distance(a: &[u8], b: &[u8]) -> usize {
  a.iter()
    .zip(b.iter())
    .map(|(&x, &y)| (x ^ y).count_ones() as usize)
    .sum()
}

struct StoredChunkUpsert {
  range: ByteRange,
  index: Option<usize>,
  vec: Option<Vec<f32>>,
  text: Option<String>,
}

impl StoredChunkUpsert {
  fn new(
    range: ByteRange,
    index: Option<usize>,
    vec: Option<Vec<f32>>,
    text: Option<String>,
  ) -> Self {
    Self {
      range,
      index,
      vec,
      text,
    }
  }
}

fn quantize(embedding: &[f32]) -> Vec<u8> {
  assert!(embedding.len().is_multiple_of(8));
  let bytes: Vec<u8> =
    embedding.iter().map(|x| x.clamp(0., 1.) as u8).collect();
  let mut quantised = Vec::with_capacity(embedding.len() / 8);
  for i in (0..bytes.len()).step_by(8) {
    let mut byte = 0u8;
    for j in 0..8 {
      byte |= bytes[i + j] << j;
    }
    quantised.push(byte);
  }

  quantised
}

enum StoredChunkVec {
  F32(Vec<f32>),
  Binary(Vec<u8>),
}

impl StoredChunkVec {
  fn new(data_type: VectorDataType, vec: Vec<f32>) -> Self {
    match data_type {
      VectorDataType::F32 => StoredChunkVec::F32(vec),
      VectorDataType::Binary => StoredChunkVec::Binary(quantize(&vec)),
    }
  }
}

struct StoredChunk {
  uri: String,
  vec: StoredChunkVec,
  text: String,
  range: ByteRange,
}

impl StoredChunk {
  fn new(
    uri: String,
    vec: StoredChunkVec,
    text: String,
    range: ByteRange,
  ) -> Self {
    Self {
      uri,
      vec,
      text,
      range,
    }
  }
}

struct VectorStoreInner {
  store: IndexMap<String, Vec<StoredChunk>>,
  data_type: VectorDataType,
}

pub(crate) struct VectorStore {
  file_store: Arc<FileStore>,
  crawl: Option<Arc<Mutex<Crawl>>>,
  splitter: Arc<Box<dyn Splitter + Send + Sync>>,
  embedding_model: Arc<Box<dyn EmbeddingModel + Send + Sync>>,
  vector_store: Arc<RwLock<VectorStoreInner>>,
  config: Config,
  debounce_tx: Sender<String>,
}

mod backend;
mod inner;
mod store;
