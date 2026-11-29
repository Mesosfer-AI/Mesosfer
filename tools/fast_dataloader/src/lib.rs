//! Pattern C high-efficiency Rust data pipeline for Mesosfer pretraining.
//!
//! Parses `NCTK` tokenizer blobs serialized by Python, reads Parquet `text` columns via Arrow,
//! and delegates Stage 1 pre-tokenization + Stage 2 shared-mmap loading to `pretok`.

use std::fs::File;
use std::path::PathBuf;

use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use rustc_hash::FxHashMap;
use tiktoken_rs::{CoreBPE, Rank};

pub mod pretok;

const TOKENIZER_MAGIC: &[u8; 4] = b"NCTK";

/// Deterministic SplitMix64 PRNG for reproducible Feistel permutations.
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

struct CursorReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CursorReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "Tokenizer blob offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "Unexpected EOF in tokenizer blob at offset {} (need {} bytes, have {})",
                self.pos,
                len,
                self.data.len().saturating_sub(self.pos)
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// Parses the binary tokenizer blob serialized by Python `_serialize_tokenizer_for_rust`.
pub fn parse_tokenizer_blob(bytes: &[u8]) -> Result<(CoreBPE, u32), String> {
    let mut reader = CursorReader::new(bytes);
    let magic = reader.read_bytes(4)?;
    if magic != TOKENIZER_MAGIC {
        return Err(format!("Invalid tokenizer magic: {:?}", magic));
    }

    let bos_token_id = reader.read_u32()?;
    let pat_len = reader.read_u32()? as usize;
    let pat_bytes = reader.read_bytes(pat_len)?;
    let pattern =
        std::str::from_utf8(pat_bytes).map_err(|e| format!("Invalid pattern UTF-8: {e}"))?;

    let num_ranks = reader.read_u32()? as usize;
    let mut encoder: FxHashMap<Vec<u8>, Rank> =
        FxHashMap::with_capacity_and_hasher(num_ranks, Default::default());
    for _ in 0..num_ranks {
        let key_len = reader.read_u32()? as usize;
        let key = reader.read_bytes(key_len)?.to_vec();
        let rank = reader.read_u32()?;
        encoder.insert(key, rank);
    }

    let num_special = reader.read_u32()? as usize;
    let mut special_tokens: FxHashMap<String, Rank> =
        FxHashMap::with_capacity_and_hasher(num_special, Default::default());
    for _ in 0..num_special {
        let key_len = reader.read_u32()? as usize;
        let key_bytes = reader.read_bytes(key_len)?;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|e| format!("Invalid special token UTF-8: {e}"))?
            .to_owned();
        let rank = reader.read_u32()?;
        special_tokens.insert(key, rank);
    }

    let bpe = CoreBPE::new(encoder, special_tokens, pattern)
        .map_err(|e| format!("Failed to construct CoreBPE: {e}"))?;
    Ok((bpe, bos_token_id))
}

#[inline]
pub(crate) fn read_parquet_num_row_groups(path: &PathBuf) -> Result<usize, String> {
    let file =
        File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("Failed to read parquet metadata {}: {e}", path.display()))?;
    Ok(builder.metadata().num_row_groups())
}

#[inline]
pub(crate) fn read_parquet_row_group_texts(path: &PathBuf, rg_idx: usize) -> Result<Vec<String>, String> {
    let file =
        File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("Failed to open parquet reader {}: {e}", path.display()))?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["text"]);
    let reader = builder
        .with_row_groups(vec![rg_idx])
        .with_projection(mask)
        .with_batch_size(65_536)
        .build()
        .map_err(|e| format!("Failed to build parquet batch reader: {e}"))?;

    let mut texts = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| format!("Parquet read error: {e}"))?;
        let col_idx = batch
            .schema()
            .index_of("text")
            .map_err(|e| format!("Missing 'text' column in parquet: {e}"))?;
        let col = batch.column(col_idx);
        texts.reserve(col.len());
        if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    texts.push(arr.value(i).to_owned());
                }
            }
        } else {
            return Err(format!("Unsupported Arrow column type for 'text': {:?}", col.data_type()));
        }
    }
    Ok(texts)
}
