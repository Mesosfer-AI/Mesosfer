//! Pattern C: Two-Stage Multi-GPU-Ready Pretraining Data Pipeline for Mesosfer.
//!
//! Stage 1 (offline 1x): `pretokenize_parquet_files` strips base64 notebook output blobs,
//! encodes text with the active Mesosfer BPE tokenizer (skipping empty docs to match
//! `len(tokens) > 1`), and writes `.tok.bin` (`u16`/`u32`) + `.tok.idx` (`u64` offsets).
//!
//! Stage 2 (live trainer): `PretokDataLoader` memory-maps `.tok.bin` + `.tok.idx`
//! read-only, honors Mesosfer's `val_` prefix split convention (falling back to the last
//! shard), shards across DDP ranks via O(1)-RAM Feistel permutation, and packs
//! BOS-aligned best-fit batches via `BTreeMap` over 16-byte `DocRef` descriptors.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::slice;

#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use regex::Regex;

use crate::{
    parse_tokenizer_blob, read_parquet_num_row_groups, read_parquet_row_group_texts, SplitMix64,
};

pub const TOK_BIN_MAGIC: &[u8; 8] = b"NCTOKBIN";
pub const TOK_IDX_MAGIC: &[u8; 8] = b"NCTOKIDX";
pub const STATE_MAGIC: &[u8; 8] = b"NCPSTATE";
pub const FORMAT_VERSION: u32 = 1;
/// Bit 30 set on `u32` SFT tokens with `loss_mask == 0` (unsupervised prompt/BOS/tool_output/pad).
pub const SFT_UNSUP_BIT: u32 = 0x4000_0000;
/// Lower 30 bits holding the real vocabulary token ID (`0 .. vocab_size`).
pub const SFT_TOK_MASK: u32 = 0x3FFF_FFFF;
const HEADER_LEN: usize = 32;
const NOTEBOOK_MARKER: &str = "\"output_type\"";
const NOTEBOOK_BLOB_PATTERN: &str = r#""(image/\w+|application/pdf)": "[A-Za-z0-9+/=\\n]{200,}""#;

/// Summary produced by Stage 1 offline pre-tokenization.
#[derive(Debug, Clone)]
pub struct PretokenizeStats {
    pub num_shards: usize,
    pub total_docs: u64,
    pub total_tokens: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub dtype_bytes: u32,
}

#[inline]
fn strip_notebook_blobs<'a>(text: &'a str, blob_re: &Regex) -> Cow<'a, str> {
    if !text.contains(NOTEBOOK_MARKER) {
        return Cow::Borrowed(text);
    }
    blob_re.replace_all(text, r#""$1": "<stripped>""#)
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Converts all `*.parquet` files in `input_dir` into `.tok.bin` + `.tok.idx` in `output_dir`.
pub fn pretokenize_parquet_dir(
    input_dir: &Path,
    output_dir: &Path,
    tok_blob: &[u8],
    num_threads: usize,
) -> Result<PretokenizeStats, String> {
    let mut parquet_paths: Vec<PathBuf> = fs::read_dir(input_dir)
        .map_err(|e| format!("Failed to read input dir {}: {e}", input_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("parquet")
                && !p.to_string_lossy().ends_with(".tmp")
        })
        .collect();
    parquet_paths.sort();
    if parquet_paths.is_empty() {
        return Err(format!("No .parquet files found in {}", input_dir.display()));
    }
    pretokenize_parquet_files(&parquet_paths, output_dir, tok_blob, num_threads)
}

/// Converts an explicit list of Parquet files into `.tok.bin` + `.tok.idx` in `output_dir`.
pub fn pretokenize_parquet_files(
    parquet_paths: &[PathBuf],
    output_dir: &Path,
    tok_blob: &[u8],
    num_threads: usize,
) -> Result<PretokenizeStats, String> {
    if parquet_paths.is_empty() {
        return Err("No .parquet files provided for pretokenization".to_string());
    }
    let (bpe, bos_token_id) = parse_tokenizer_blob(tok_blob)?;
    let vocab_size = infer_vocab_size_from_blob(tok_blob, bos_token_id)?;
    let dtype_bytes: u32 = if vocab_size <= 65_536 { 2 } else { 4 };
    let blob_re = Regex::new(NOTEBOOK_BLOB_PATTERN)
        .map_err(|e| format!("Failed to compile notebook blob regex: {e}"))?;

    fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create output dir {}: {e}", output_dir.display()))?;

    let pool = ThreadPoolBuilder::new()
        .num_threads(num_threads.max(1))
        .build()
        .map_err(|e| format!("Failed to build rayon thread pool: {e}"))?;

    let mut total_docs: u64 = 0;
    let mut total_tokens: u64 = 0;
    let mut input_bytes: u64 = 0;
    let mut output_bytes: u64 = 0;

    for pq_path in parquet_paths {
        input_bytes += fs::metadata(pq_path).map(|m| m.len()).unwrap_or(0);
        let stem = pq_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid parquet filename: {}", pq_path.display()))?;
        let bin_path = output_dir.join(format!("{stem}.tok.bin"));
        let idx_path = output_dir.join(format!("{stem}.tok.idx"));

        let num_rgs = read_parquet_num_row_groups(pq_path)?;
        let mut shard_docs: u64 = 0;
        let mut shard_tokens: u64 = 0;
        let mut offsets: Vec<u64> = Vec::new();
        offsets.push(0);

        let bin_file = File::create(&bin_path)
            .map_err(|e| format!("Failed to create {}: {e}", bin_path.display()))?;
        let mut bin_writer = BufWriter::with_capacity(4 * 1024 * 1024, bin_file);
        bin_writer
            .write_all(&[0u8; HEADER_LEN])
            .map_err(|e| format!("Write header placeholder failed: {e}"))?;

        for rg_idx in 0..num_rgs {
            let texts = read_parquet_row_group_texts(pq_path, rg_idx)?;
            if texts.is_empty() {
                continue;
            }
            let tokenized: Vec<Option<Vec<u32>>> = pool.install(|| {
                texts
                    .par_iter()
                    .map(|raw_text| {
                        let clean = strip_notebook_blobs(raw_text, &blob_re);
                        let toks = bpe.encode_ordinary(&clean);
                        // Skip empty documents (matches `len(tokens) > 1` in Python dataloader)
                        if toks.is_empty() {
                            return None;
                        }
                        let mut doc = Vec::with_capacity(toks.len() + 1);
                        doc.push(bos_token_id);
                        doc.extend(toks);
                        Some(doc)
                    })
                    .collect()
            });

            for doc in tokenized.into_iter().flatten() {
                if dtype_bytes == 2 {
                    for &tok in &doc {
                        if tok > u16::MAX as u32 {
                            return Err(format!(
                                "Token ID {tok} exceeds u16::MAX despite vocab_size={vocab_size}"
                            ));
                        }
                        bin_writer
                            .write_all(&(tok as u16).to_le_bytes())
                            .map_err(|e| format!("Write token failed: {e}"))?;
                    }
                } else {
                    for &tok in &doc {
                        bin_writer
                            .write_all(&tok.to_le_bytes())
                            .map_err(|e| format!("Write token failed: {e}"))?;
                    }
                }
                shard_tokens += doc.len() as u64;
                shard_docs += 1;
                offsets.push(shard_tokens);
            }
        }

        bin_writer
            .flush()
            .map_err(|e| format!("Flush {} failed: {e}", bin_path.display()))?;
        let mut raw_bin_file = bin_writer
            .into_inner()
            .map_err(|e| format!("Unwrap BufWriter failed: {e}"))?;
        raw_bin_file
            .seek(std::io::SeekFrom::Start(0))
            .map_err(|e| format!("Seek header failed: {e}"))?;
        let mut bin_hdr = [0u8; HEADER_LEN];
        bin_hdr[0..8].copy_from_slice(TOK_BIN_MAGIC);
        bin_hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        bin_hdr[12..16].copy_from_slice(&dtype_bytes.to_le_bytes());
        bin_hdr[16..20].copy_from_slice(&bos_token_id.to_le_bytes());
        bin_hdr[20..24].copy_from_slice(&vocab_size.to_le_bytes());
        bin_hdr[24..32].copy_from_slice(&shard_tokens.to_le_bytes());
        raw_bin_file
            .write_all(&bin_hdr)
            .map_err(|e| format!("Write final bin header failed: {e}"))?;
        raw_bin_file
            .flush()
            .map_err(|e| format!("Flush final bin header failed: {e}"))?;

        let idx_file = File::create(&idx_path)
            .map_err(|e| format!("Failed to create {}: {e}", idx_path.display()))?;
        let mut idx_writer = BufWriter::with_capacity(1024 * 1024, idx_file);
        let mut idx_hdr = [0u8; HEADER_LEN];
        idx_hdr[0..8].copy_from_slice(TOK_IDX_MAGIC);
        idx_hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        idx_hdr[12..16].copy_from_slice(&(num_rgs as u32).to_le_bytes());
        idx_hdr[16..24].copy_from_slice(&shard_docs.to_le_bytes());
        idx_hdr[24..32].copy_from_slice(&shard_tokens.to_le_bytes());
        idx_writer
            .write_all(&idx_hdr)
            .map_err(|e| format!("Write idx header failed: {e}"))?;
        for off in &offsets {
            idx_writer
                .write_all(&off.to_le_bytes())
                .map_err(|e| format!("Write idx offset failed: {e}"))?;
        }
        idx_writer
            .flush()
            .map_err(|e| format!("Flush idx failed: {e}"))?;

        output_bytes += fs::metadata(&bin_path).map(|m| m.len()).unwrap_or(0);
        output_bytes += fs::metadata(&idx_path).map(|m| m.len()).unwrap_or(0);
        total_docs += shard_docs;
        total_tokens += shard_tokens;
    }

    Ok(PretokenizeStats {
        num_shards: parquet_paths.len(),
        total_docs,
        total_tokens,
        input_bytes,
        output_bytes,
        dtype_bytes,
    })
}

fn infer_vocab_size_from_blob(bytes: &[u8], bos_token_id: u32) -> Result<u32, String> {
    if bytes.len() < 16 || &bytes[0..4] != b"NCTK" {
        return Err("Invalid NCTK tokenizer blob".to_string());
    }
    let mut pos = 8usize;
    let pat_len = read_u32_le(bytes, pos) as usize;
    pos += 4 + pat_len;
    let num_ranks = read_u32_le(bytes, pos) as usize;
    pos += 4;
    let mut max_id = bos_token_id;
    for _ in 0..num_ranks {
        let klen = read_u32_le(bytes, pos) as usize;
        pos += 4 + klen;
        let rank = read_u32_le(bytes, pos);
        pos += 4;
        if rank > max_id {
            max_id = rank;
        }
    }
    let num_special = read_u32_le(bytes, pos) as usize;
    pos += 4;
    for _ in 0..num_special {
        let klen = read_u32_le(bytes, pos) as usize;
        pos += 4 + klen;
        let rank = read_u32_le(bytes, pos);
        pos += 4;
        if rank > max_id {
            max_id = rank;
        }
    }
    Ok(max_id + 1)
}

/// O(1)-RAM bijective 4-round cycle-walking Feistel permutation over `0..n`.
#[derive(Debug, Clone)]
pub struct FeistelPerm {
    n: u64,
    half_bits: u32,
    mask: u64,
    round_keys: [u64; 4],
}

impl FeistelPerm {
    pub fn new(n: u64, seed: u64, epoch: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let round_keys = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        if n <= 1 {
            return Self {
                n,
                half_bits: 1,
                mask: 1,
                round_keys,
            };
        }
        let bits = (64 - (n - 1).leading_zeros()).max(2);
        let even_bits = if bits % 2 == 1 { bits + 1 } else { bits };
        let half_bits = even_bits / 2;
        let mask = (1u64 << half_bits) - 1;
        Self {
            n,
            half_bits,
            mask,
            round_keys,
        }
    }

    #[inline]
    fn mix(v: u64) -> u64 {
        let mut z = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn get(&self, idx: u64) -> u64 {
        if self.n <= 1 {
            return 0;
        }
        let mut x = idx;
        loop {
            let mut l = (x >> self.half_bits) & self.mask;
            let mut r = x & self.mask;
            for rk in self.round_keys {
                let f = Self::mix(r ^ rk) & self.mask;
                let next_r = l ^ f;
                l = r;
                r = next_r;
            }
            x = (l << self.half_bits) | r;
            if x < self.n {
                return x;
            }
        }
    }
}

/// 16-byte lightweight document descriptor stored in `BTreeMap` (zero heap allocation per doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DocRef {
    shard_idx: u32,
    len: u32,
    tok_offset: u64,
}

struct MappedShard {
    bin_mmap: Mmap,
    idx_mmap: Mmap,
    dtype_bytes: u32,
    num_docs: u64,
    cum_doc_start: u64,
}

impl MappedShard {
    fn open(bin_path: &Path, idx_path: &Path, cum_doc_start: u64, random_hint: bool) -> Result<Self, String> {
        let bin_file =
            File::open(bin_path).map_err(|e| format!("Failed to open {}: {e}", bin_path.display()))?;
        let idx_file =
            File::open(idx_path).map_err(|e| format!("Failed to open {}: {e}", idx_path.display()))?;

        // SAFETY: Files are immutable pre-tokenized read-only shards mapped for read access only.
        let bin_mmap = unsafe {
            Mmap::map(&bin_file).map_err(|e| format!("mmap {} failed: {e}", bin_path.display()))?
        };
        let idx_mmap = unsafe {
            Mmap::map(&idx_file).map_err(|e| format!("mmap {} failed: {e}", idx_path.display()))?
        };

        if bin_mmap.len() < HEADER_LEN || &bin_mmap[0..8] != TOK_BIN_MAGIC {
            return Err(format!("Invalid .tok.bin header in {}", bin_path.display()));
        }
        if idx_mmap.len() < HEADER_LEN || &idx_mmap[0..8] != TOK_IDX_MAGIC {
            return Err(format!("Invalid .tok.idx header in {}", idx_path.display()));
        }

        let bin_ver = read_u32_le(&bin_mmap, 8);
        let idx_ver = read_u32_le(&idx_mmap, 8);
        if bin_ver != FORMAT_VERSION || idx_ver != FORMAT_VERSION {
            return Err(format!("Unsupported format version: bin={bin_ver}, idx={idx_ver}"));
        }

        let dtype_bytes = read_u32_le(&bin_mmap, 12);
        if dtype_bytes != 2 && dtype_bytes != 4 {
            return Err(format!("Unsupported token dtype_bytes={dtype_bytes}"));
        }
        let bin_total_tokens = read_u64_le(&bin_mmap, 24);
        let num_docs = read_u64_le(&idx_mmap, 16);
        let idx_total_tokens = read_u64_le(&idx_mmap, 24);
        if bin_total_tokens != idx_total_tokens {
            return Err(format!(
                "Token count mismatch between {} ({}) and {} ({})",
                bin_path.display(),
                bin_total_tokens,
                idx_path.display(),
                idx_total_tokens
            ));
        }

        let expected_bin_len = HEADER_LEN + (bin_total_tokens as usize) * (dtype_bytes as usize);
        let expected_idx_len = HEADER_LEN + ((num_docs as usize) + 1) * 8;
        if bin_mmap.len() < expected_bin_len || idx_mmap.len() < expected_idx_len {
            return Err(format!("Truncated shard files for {}", bin_path.display()));
        }

        #[cfg(unix)]
        {
            let _ = idx_mmap.advise(Advice::Sequential);
            let _ = bin_mmap.advise(if random_hint {
                Advice::Random
            } else {
                Advice::Sequential
            });
        }
        #[cfg(not(unix))]
        let _ = random_hint;

        Ok(Self {
            bin_mmap,
            idx_mmap,
            dtype_bytes,
            num_docs,
            cum_doc_start,
        })
    }

    #[inline]
    fn doc_bounds(&self, local_doc_idx: u64) -> (u64, u32) {
        let base = HEADER_LEN + (local_doc_idx as usize) * 8;
        let start = read_u64_le(&self.idx_mmap, base);
        let end = read_u64_le(&self.idx_mmap, base + 8);
        (start, (end - start) as u32)
    }

    #[inline]
    fn copy_tokens_i32(&self, tok_offset: u64, len: usize, dst: &mut [i32]) {
        let byte_start = HEADER_LEN + (tok_offset as usize) * (self.dtype_bytes as usize);
        if self.dtype_bytes == 2 {
            let src = &self.bin_mmap[byte_start..byte_start + len * 2];
            for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = u16::from_le_bytes([chunk[0], chunk[1]]) as i32;
            }
        } else {
            let src = &self.bin_mmap[byte_start..byte_start + len * 4];
            for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i32;
            }
        }
    }

    #[inline]
    fn copy_tokens_i64(&self, tok_offset: u64, len: usize, dst: &mut [i64]) {
        let byte_start = HEADER_LEN + (tok_offset as usize) * (self.dtype_bytes as usize);
        if self.dtype_bytes == 2 {
            let src = &self.bin_mmap[byte_start..byte_start + len * 2];
            for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = u16::from_le_bytes([chunk[0], chunk[1]]) as i64;
            }
        } else {
            let src = &self.bin_mmap[byte_start..byte_start + len * 4];
            for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64;
            }
        }
    }
}

trait TokenSink {
    fn write_from_shard(&mut self, shard: &MappedShard, tok_offset: u64, len: usize);
}

impl TokenSink for [i32] {
    #[inline]
    fn write_from_shard(&mut self, shard: &MappedShard, tok_offset: u64, len: usize) {
        shard.copy_tokens_i32(tok_offset, len, self);
    }
}

impl TokenSink for [i64] {
    #[inline]
    fn write_from_shard(&mut self, shard: &MappedShard, tok_offset: u64, len: usize) {
        shard.copy_tokens_i64(tok_offset, len, self);
    }
}

fn select_split_shards(mut bin_paths: Vec<PathBuf>, is_val: bool, dir: &Path) -> Result<Vec<PathBuf>, String> {
    let val_paths: Vec<PathBuf> = bin_paths
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("val_"))
                .unwrap_or(false)
        })
        .cloned()
        .collect();

    let selected: Vec<PathBuf> = if !val_paths.is_empty() {
        if is_val {
            val_paths
        } else {
            bin_paths
                .into_iter()
                .filter(|p| !val_paths.contains(p))
                .collect()
        }
    } else if is_val {
        vec![bin_paths.pop().unwrap()]
    } else if bin_paths.len() > 1 {
        bin_paths.pop();
        bin_paths
    } else {
        bin_paths
    };

    if selected.is_empty() {
        return Err(format!(
            "No {} .tok.bin shards found in {}",
            if is_val { "val" } else { "train" },
            dir.display()
        ));
    }
    Ok(selected)
}

/// Pattern C Stage 2 Loader: read-only shared `mmap` + `DocRef` BTreeMap best-fit packing.
pub struct PretokDataLoader {
    shards: Vec<MappedShard>,
    total_docs: u64,
    b: usize,
    t: usize,
    ddp_rank: usize,
    ddp_world_size: usize,
    refill_batch_size: usize,
    buffer_size: usize,
    shuffle_seed: i64,

    epoch: u64,
    doc_cursor: u64,
    docs_emitted: u64,
    perm: Option<FeistelPerm>,
    doc_buffer: BTreeMap<(usize, u64), DocRef>,
    next_seq_id: u64,
    pending_tail: Option<DocRef>,
}

impl PretokDataLoader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pretok_dir: &Path,
        is_val: bool,
        b: usize,
        t: usize,
        ddp_rank: usize,
        ddp_world_size: usize,
        resume_doc_cursor: u64,
        resume_epoch: u64,
        refill_batch_size: usize,
        buffer_size: usize,
        shuffle_seed: i64,
    ) -> Result<Self, String> {
        if b == 0 || t == 0 || buffer_size == 0 || refill_batch_size == 0 {
            return Err("B, T, buffer_size, and refill_batch_size must be > 0".to_string());
        }
        if ddp_world_size == 0 || ddp_rank >= ddp_world_size {
            return Err(format!(
                "Invalid DDP config: rank={ddp_rank}, world_size={ddp_world_size}"
            ));
        }

        let mut bin_paths: Vec<PathBuf> = fs::read_dir(pretok_dir)
            .map_err(|e| format!("Failed to read {}: {e}", pretok_dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.ends_with(".tok.bin"))
                    .unwrap_or(false)
            })
            .collect();
        bin_paths.sort();
        if bin_paths.is_empty() {
            return Err(format!("No .tok.bin shards found in {}", pretok_dir.display()));
        }

        let selected = select_split_shards(bin_paths, is_val, pretok_dir)?;
        let random_hint = shuffle_seed >= 0;
        let mut shards = Vec::with_capacity(selected.len());
        let mut total_docs: u64 = 0;
        for bin_path in selected {
            let fname = bin_path.file_name().unwrap().to_str().unwrap();
            let stem = fname.strip_suffix(".tok.bin").unwrap();
            let idx_path = pretok_dir.join(format!("{stem}.tok.idx"));
            let shard = MappedShard::open(&bin_path, &idx_path, total_docs, random_hint)?;
            if shard.num_docs > 0 {
                total_docs += shard.num_docs;
                shards.push(shard);
            }
        }
        if total_docs == 0 {
            return Err("Selected shards contain 0 documents".to_string());
        }

        let epoch = resume_epoch.max(1);
        let perm = if shuffle_seed >= 0 {
            Some(FeistelPerm::new(total_docs, shuffle_seed as u64, epoch))
        } else {
            None
        };
        // Avoid preloading duplicate epochs into doc_buffer on small train or val shards.
        let eff_buffer_size = buffer_size.min(total_docs as usize).max(1);

        Ok(Self {
            shards,
            total_docs,
            b,
            t,
            ddp_rank,
            ddp_world_size,
            refill_batch_size,
            buffer_size: eff_buffer_size,
            shuffle_seed,
            epoch,
            doc_cursor: resume_doc_cursor,
            docs_emitted: 0,
            perm,
            doc_buffer: BTreeMap::new(),
            next_seq_id: 0,
            pending_tail: None,
        })
    }

    #[inline]
    fn resolve_global_doc(&self, global_doc_id: u64) -> DocRef {
        let shard_idx = match self
            .shards
            .binary_search_by_key(&global_doc_id, |s| s.cum_doc_start)
        {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        let shard = &self.shards[shard_idx];
        let local_idx = global_doc_id - shard.cum_doc_start;
        let (tok_offset, len) = shard.doc_bounds(local_idx);
        DocRef {
            shard_idx: shard_idx as u32,
            len,
            tok_offset,
        }
    }

    fn refill_one_chunk(&mut self) {
        let mut added = 0usize;
        while added < self.refill_batch_size {
            let global_pos = self.doc_cursor * (self.ddp_world_size as u64) + (self.ddp_rank as u64);
            if global_pos >= self.total_docs {
                self.epoch += 1;
                self.doc_cursor = 0;
                if self.shuffle_seed >= 0 {
                    self.perm = Some(FeistelPerm::new(
                        self.total_docs,
                        self.shuffle_seed as u64,
                        self.epoch,
                    ));
                }
                continue;
            }
            let mapped_id = match &self.perm {
                Some(p) => p.get(global_pos),
                None => global_pos,
            };
            let doc_ref = self.resolve_global_doc(mapped_id);
            let seq_id = self.next_seq_id;
            self.next_seq_id += 1;
            self.doc_buffer.insert((doc_ref.len as usize, seq_id), doc_ref);
            self.doc_cursor += 1;
            added += 1;
        }
    }

    /// Returns the BOS token ID stored in the first `.tok.bin` header.
    pub fn bos_token_id(&self) -> u32 {
        read_u32_le(&self.shards[0].bin_mmap, 16)
    }

    /// Returns the unmasked BOS token ID (`0 .. vocab_size`).
    pub fn bos_token_id_clean(&self) -> u32 {
        self.bos_token_id() & SFT_TOK_MASK
    }

    /// Returns total number of documents/conversations across selected shards.
    pub fn total_docs(&self) -> u64 {
        self.total_docs
    }

    /// Returns number of complete documents emitted so far (used for SFT epoch tracking).
    pub fn docs_emitted(&self) -> u64 {
        self.docs_emitted
    }

    /// Returns the vocabulary size stored in the first `.tok.bin` header.
    pub fn vocab_size(&self) -> u32 {
        read_u32_le(&self.shards[0].bin_mmap, 20)
    }

    fn fill_batch_generic<S: TokenSink + ?Sized>(
        &mut self,
        out_buf: &mut S,
        buf_len: usize,
        zero_drop: bool,
    ) -> Result<(u64, u64), String>
    where
        S: std::ops::IndexMut<std::ops::Range<usize>, Output = S>,
    {
        let row_capacity = self.t + 1;
        let expected = self.b * row_capacity;
        if buf_len != expected {
            return Err(format!("Output buffer mismatch: expected {expected}, got {buf_len}"));
        }

        for row_idx in 0..self.b {
            let row_offset = row_idx * row_capacity;
            let mut pos = 0usize;
            if zero_drop {
                if let Some(tail) = self.pending_tail.take() {
                    let take = (tail.len as usize).min(row_capacity);
                    out_buf[row_offset..row_offset + take].write_from_shard(
                        &self.shards[tail.shard_idx as usize],
                        tail.tok_offset,
                        take,
                    );
                    if tail.len as usize > take {
                        self.pending_tail = Some(DocRef {
                            shard_idx: tail.shard_idx,
                            len: tail.len - (take as u32),
                            tok_offset: tail.tok_offset + (take as u64),
                        });
                    }
                    pos += take;
                }
            }
            while pos < row_capacity {
                while self.doc_buffer.len() < self.buffer_size {
                    self.refill_one_chunk();
                }

                let remaining = row_capacity - pos;
                let best_key = self
                    .doc_buffer
                    .range(..=(remaining, u64::MAX))
                    .next_back()
                    .map(|(&(best_len, _), _)| {
                        *self
                            .doc_buffer
                            .range((best_len, 0)..=(best_len, u64::MAX))
                            .next()
                            .expect("best_len exists")
                            .0
                    });

                if let Some(key) = best_key {
                    let doc_ref = self.doc_buffer.remove(&key).expect("key exists");
                    let doc_len = doc_ref.len as usize;
                    out_buf[row_offset + pos..row_offset + pos + doc_len].write_from_shard(
                        &self.shards[doc_ref.shard_idx as usize],
                        doc_ref.tok_offset,
                        doc_len,
                    );
                    pos += doc_len;
                } else {
                    let (_, doc_ref) = self.doc_buffer.pop_first().expect("doc_buffer non-empty");
                    out_buf[row_offset + pos..row_offset + pos + remaining].write_from_shard(
                        &self.shards[doc_ref.shard_idx as usize],
                        doc_ref.tok_offset,
                        remaining,
                    );
                    if zero_drop && (doc_ref.len as usize) > remaining {
                        self.pending_tail = Some(DocRef {
                            shard_idx: doc_ref.shard_idx,
                            len: doc_ref.len - (remaining as u32),
                            tok_offset: doc_ref.tok_offset + (remaining as u64),
                        });
                    }
                    pos += remaining;
                }
            }
        }

        Ok((self.doc_cursor, self.epoch))
    }

    pub fn fill_next_batch_i32(&mut self, out_buf: &mut [i32]) -> Result<(u64, u64), String> {
        let len = out_buf.len();
        self.fill_batch_generic(out_buf, len, false)
    }

    /// Fills the next batch without discarding overflow document tails (carried to next row).
    pub fn fill_next_batch_zero_drop_i32(&mut self, out_buf: &mut [i32]) -> Result<(u64, u64), String> {
        let len = out_buf.len();
        self.fill_batch_generic(out_buf, len, true)
    }

    /// SFT best-fit packing: packs complete conversations without ever cropping,
    /// padding unused row tails with unsupervised BOS (`bos_id | SFT_UNSUP_BIT`).
    pub fn fill_next_batch_sft_i32(&mut self, out_buf: &mut [i32]) -> Result<(u64, u64), String> {
        let row_capacity = self.t + 1;
        let expected = self.b * row_capacity;
        if out_buf.len() != expected {
            return Err(format!("Output buffer mismatch: expected {expected}, got {}", out_buf.len()));
        }
        let pad_tok = (self.bos_token_id_clean() | SFT_UNSUP_BIT) as i32;

        for row_idx in 0..self.b {
            let row_offset = row_idx * row_capacity;
            let mut pos = 0usize;
            let mut skipped_guard = 0u64;
            while pos < row_capacity {
                while self.doc_buffer.len() < self.buffer_size {
                    self.refill_one_chunk();
                }

                let remaining = row_capacity - pos;
                let best_key = self
                    .doc_buffer
                    .range(..=(remaining, u64::MAX))
                    .next_back()
                    .map(|(&(best_len, _), _)| {
                        *self
                            .doc_buffer
                            .range((best_len, 0)..=(best_len, u64::MAX))
                            .next()
                            .expect("best_len exists")
                            .0
                    });

                if let Some(key) = best_key {
                    let doc_ref = self.doc_buffer.remove(&key).expect("key exists");
                    let doc_len = doc_ref.len as usize;
                    out_buf[row_offset + pos..row_offset + pos + doc_len].write_from_shard(
                        &self.shards[doc_ref.shard_idx as usize],
                        doc_ref.tok_offset,
                        doc_len,
                    );
                    pos += doc_len;
                    self.docs_emitted += 1;
                } else if pos == 0 {
                    // Safety guard: skip any conversation exceeding row_capacity rather than cropping.
                    let _ = self.doc_buffer.pop_first();
                    self.docs_emitted += 1;
                    skipped_guard += 1;
                    if skipped_guard > self.total_docs {
                        return Err(format!(
                            "All {} SFT conversations exceed row_capacity={row_capacity}",
                            self.total_docs
                        ));
                    }
                } else {
                    out_buf[row_offset + pos..row_offset + row_capacity].fill(pad_tok);
                    break;
                }
            }
        }
        Ok((self.doc_cursor, self.epoch))
    }

    /// Metadata-only simulation over `.tok.idx` document lengths returning the exact number of
    /// SFT micro-batches required to emit `total_docs * target_epochs` conversations, then resets
    /// the loader back to `(doc_cursor=0, epoch=1)`.
    pub fn count_sft_micro_batches(&mut self, target_epochs: u64) -> Result<usize, String> {
        let target_docs = self.total_docs.saturating_mul(target_epochs.max(1));
        if target_docs == 0 {
            return Ok(0);
        }
        let row_capacity = self.t + 1;
        self.epoch = 1;
        self.doc_cursor = 0;
        self.docs_emitted = 0;
        self.next_seq_id = 0;
        self.pending_tail = None;
        self.doc_buffer.clear();
        self.perm = if self.shuffle_seed >= 0 {
            Some(FeistelPerm::new(self.total_docs, self.shuffle_seed as u64, 1))
        } else {
            None
        };

        let mut micro_batches = 0usize;
        while self.docs_emitted < target_docs {
            for _row_idx in 0..self.b {
                let mut pos = 0usize;
                let mut skipped_guard = 0u64;
                while pos < row_capacity {
                    while self.doc_buffer.len() < self.buffer_size {
                        self.refill_one_chunk();
                    }
                    let remaining = row_capacity - pos;
                    let best_key = self
                        .doc_buffer
                        .range(..=(remaining, u64::MAX))
                        .next_back()
                        .map(|(&(best_len, _), _)| {
                            *self
                                .doc_buffer
                                .range((best_len, 0)..=(best_len, u64::MAX))
                                .next()
                                .expect("best_len exists")
                                .0
                        });
                    if let Some(key) = best_key {
                        let doc_ref = self.doc_buffer.remove(&key).expect("key exists");
                        pos += doc_ref.len as usize;
                        self.docs_emitted += 1;
                    } else if pos == 0 {
                        let _ = self.doc_buffer.pop_first();
                        self.docs_emitted += 1;
                        skipped_guard += 1;
                        if skipped_guard > self.total_docs {
                            return Err(format!(
                                "All {} SFT conversations exceed row_capacity={row_capacity}",
                                self.total_docs
                            ));
                        }
                    } else {
                        break;
                    }
                }
            }
            micro_batches += 1;
        }

        // Reset back to pristine epoch 1 start
        self.epoch = 1;
        self.doc_cursor = 0;
        self.docs_emitted = 0;
        self.next_seq_id = 0;
        self.pending_tail = None;
        self.doc_buffer.clear();
        self.perm = if self.shuffle_seed >= 0 {
            Some(FeistelPerm::new(self.total_docs, self.shuffle_seed as u64, 1))
        } else {
            None
        };
        Ok(micro_batches)
    }

    /// Single-pass sequential SFT validation packing: visits every validation conversation
    /// (`0..total_docs`) exactly once without best-fit reordering or short-doc starvation,
    /// padding unused tails with `bos | SFT_UNSUP_BIT`. Returns `Ok(false)` once exhausted.
    pub fn fill_next_batch_sft_val_i32(&mut self, out_buf: &mut [i32]) -> Result<bool, String> {
        let row_capacity = self.t + 1;
        let expected = self.b * row_capacity;
        if out_buf.len() != expected {
            return Err(format!("Output buffer mismatch: expected {expected}, got {}", out_buf.len()));
        }
        if self.doc_cursor >= self.total_docs {
            return Ok(false);
        }
        let pad_tok = (self.bos_token_id_clean() | SFT_UNSUP_BIT) as i32;
        out_buf.fill(pad_tok);
        let mut any_placed = false;

        for row_idx in 0..self.b {
            let row_offset = row_idx * row_capacity;
            let mut pos = 0usize;
            while pos < row_capacity && self.doc_cursor < self.total_docs {
                let mapped_id = match &self.perm {
                    Some(p) => p.get(self.doc_cursor),
                    None => self.doc_cursor,
                };
                let doc_ref = self.resolve_global_doc(mapped_id);
                let doc_len = doc_ref.len as usize;
                if doc_len > row_capacity {
                    // Skip overlong conversation rather than cropping
                    self.doc_cursor += 1;
                    continue;
                }
                if pos + doc_len <= row_capacity {
                    out_buf[row_offset + pos..row_offset + pos + doc_len].write_from_shard(
                        &self.shards[doc_ref.shard_idx as usize],
                        doc_ref.tok_offset,
                        doc_len,
                    );
                    pos += doc_len;
                    self.doc_cursor += 1;
                    self.docs_emitted += 1;
                    any_placed = true;
                } else {
                    break;
                }
            }
        }
        Ok(any_placed)
    }

    pub fn fill_next_batch_i64(&mut self, out_buf: &mut [i64]) -> Result<(u64, u64), String> {
        let len = out_buf.len();
        self.fill_batch_generic(out_buf, len, false)
    }

    /// Exports an exact binary snapshot of `(doc_cursor, epoch, next_seq_id, doc_buffer, docs_emitted)` for bit-identical mid-epoch resume.
    pub fn export_state(&self) -> Vec<u8> {
        let count = self.doc_buffer.len();
        let mut out = Vec::with_capacity(52 + count * 24);
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.doc_cursor.to_le_bytes());
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.next_seq_id.to_le_bytes());
        out.extend_from_slice(&(count as u64).to_le_bytes());
        for (&(len, seq_id), doc_ref) in &self.doc_buffer {
            out.extend_from_slice(&(len as u32).to_le_bytes());
            out.extend_from_slice(&doc_ref.shard_idx.to_le_bytes());
            out.extend_from_slice(&seq_id.to_le_bytes());
            out.extend_from_slice(&doc_ref.tok_offset.to_le_bytes());
        }
        out.extend_from_slice(&self.docs_emitted.to_le_bytes());
        out
    }

    /// Restores an exact snapshot produced by `export_state` (backward-compatible with legacy 44+24*N format).
    pub fn import_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() < 44 || &bytes[0..8] != STATE_MAGIC {
            return Err("Invalid pretok state snapshot magic".to_string());
        }
        let ver = read_u32_le(bytes, 8);
        if ver != FORMAT_VERSION {
            return Err(format!("Unsupported state snapshot version {ver}"));
        }
        self.doc_cursor = read_u64_le(bytes, 12);
        self.epoch = read_u64_le(bytes, 20);
        self.next_seq_id = read_u64_le(bytes, 28);
        let count = read_u64_le(bytes, 36) as usize;
        let legacy_len = 44 + count * 24;
        let extended_len = legacy_len + 8;
        if bytes.len() != legacy_len && bytes.len() != extended_len {
            return Err(format!(
                "Corrupt state snapshot length: expected {legacy_len} or {extended_len}, got {}",
                bytes.len()
            ));
        }

        self.doc_buffer.clear();
        self.pending_tail = None;
        let mut pos = 44usize;
        for _ in 0..count {
            let len = read_u32_le(bytes, pos);
            let shard_idx = read_u32_le(bytes, pos + 4);
            let seq_id = read_u64_le(bytes, pos + 8);
            let tok_offset = read_u64_le(bytes, pos + 16);
            pos += 24;
            if (shard_idx as usize) >= self.shards.len() {
                return Err(format!("Snapshot shard_idx {shard_idx} out of bounds"));
            }
            self.doc_buffer.insert(
                (len as usize, seq_id),
                DocRef {
                    shard_idx,
                    len,
                    tok_offset,
                },
            );
        }
        self.docs_emitted = if bytes.len() == extended_len {
            read_u64_le(bytes, pos)
        } else {
            0
        };
        self.perm = if self.shuffle_seed >= 0 {
            Some(FeistelPerm::new(
                self.total_docs,
                self.shuffle_seed as u64,
                self.epoch,
            ))
        } else {
            None
        };
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// C ABI Exports for Zero-Bloat PyTorch Consumer

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_new(
    dir_ptr: *const u8,
    dir_len: usize,
    is_val: i32,
    b: usize,
    t: usize,
    ddp_rank: usize,
    ddp_world_size: usize,
    resume_doc_cursor: u64,
    resume_epoch: u64,
    refill_batch_size: usize,
    buffer_size: usize,
    shuffle_seed: i64,
) -> *mut PretokDataLoader {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if dir_ptr.is_null() {
            return Err("null dir_ptr".to_string());
        }
        let dir_bytes = unsafe { slice::from_raw_parts(dir_ptr, dir_len) };
        let dir_str = std::str::from_utf8(dir_bytes).map_err(|e| e.to_string())?;
        PretokDataLoader::new(
            Path::new(dir_str),
            is_val != 0,
            b,
            t,
            ddp_rank,
            ddp_world_size,
            resume_doc_cursor,
            resume_epoch,
            refill_batch_size,
            buffer_size,
            shuffle_seed,
        )
    }));

    match result {
        Ok(Ok(loader)) => Box::into_raw(Box::new(loader)),
        Ok(Err(err)) => {
            eprintln!("[mesosfer_fastdata] mesosfer_pretok_loader_new error: {err}");
            std::ptr::null_mut()
        }
        Err(_) => {
            eprintln!("[mesosfer_fastdata] mesosfer_pretok_loader_new panicked");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_next_batch_i32(
    loader: *mut PretokDataLoader,
    out_ptr: *mut i32,
    out_len: usize,
    out_doc_cursor: *mut u64,
    out_epoch: *mut u64,
) -> i32 {
    if loader.is_null() || out_ptr.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let loader_ref = unsafe { &mut *loader };
        let buf = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        let (doc_cursor, epoch) = loader_ref.fill_next_batch_i32(buf)?;
        if !out_doc_cursor.is_null() {
            unsafe { *out_doc_cursor = doc_cursor };
        }
        if !out_epoch.is_null() {
            unsafe { *out_epoch = epoch };
        }
        Ok::<(), String>(())
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            eprintln!("[mesosfer_fastdata] next_batch_i32 error: {e}");
            -2
        }
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_next_batch_i64(
    loader: *mut PretokDataLoader,
    out_ptr: *mut i64,
    out_len: usize,
    out_doc_cursor: *mut u64,
    out_epoch: *mut u64,
) -> i32 {
    if loader.is_null() || out_ptr.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let loader_ref = unsafe { &mut *loader };
        let buf = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        let (doc_cursor, epoch) = loader_ref.fill_next_batch_i64(buf)?;
        if !out_doc_cursor.is_null() {
            unsafe { *out_doc_cursor = doc_cursor };
        }
        if !out_epoch.is_null() {
            unsafe { *out_epoch = epoch };
        }
        Ok::<(), String>(())
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            eprintln!("[mesosfer_fastdata] next_batch_i64 error: {e}");
            -2
        }
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_export_state(
    loader: *mut PretokDataLoader,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if loader.is_null() || out_ptr.is_null() || out_len.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let loader_ref = unsafe { &*loader };
        let mut bytes = loader_ref.export_state().into_boxed_slice();
        let len = bytes.len();
        let ptr = bytes.as_mut_ptr();
        std::mem::forget(bytes);
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
        }
    }));
    if res.is_ok() {
        0
    } else {
        -3
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            drop(unsafe { Box::from_raw(slice_ptr) });
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_import_state(
    loader: *mut PretokDataLoader,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if loader.is_null() || data_ptr.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let loader_ref = unsafe { &mut *loader };
        let data = unsafe { slice::from_raw_parts(data_ptr, data_len) };
        loader_ref.import_state(data)
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            eprintln!("[mesosfer_fastdata] import_state error: {e}");
            -2
        }
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn mesosfer_pretok_loader_free(loader: *mut PretokDataLoader) {
    if !loader.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(loader) });
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_strip_notebook_blobs_parity() {
        let re = Regex::new(NOTEBOOK_BLOB_PATTERN).unwrap();
        let payload = "iVBORw0KGgoAAAANSUhEUg".repeat(20);
        let nb = format!(
            r#"{{"cells":[{{"outputs":[{{"output_type":"display_data","data":{{"image/png": "{payload}"}}}}]}}]}}"#
        );
        let clean = strip_notebook_blobs(&nb, &re);
        assert!(clean.contains("\"image/png\": \"<stripped>\""));
        assert!(!clean.contains("iVBORw0KGgoAAAANSUhEUg"));

        let plain = format!("key = \"{payload}\"");
        assert!(matches!(strip_notebook_blobs(&plain, &re), Cow::Borrowed(_)));
    }

    #[test]
    fn test_val_prefix_split_convention() {
        let paths = vec![
            PathBuf::from("/tmp/shard_00000.tok.bin"),
            PathBuf::from("/tmp/val_shard.tok.bin"),
            PathBuf::from("/tmp/z_shard_00001.tok.bin"),
        ];
        let val = select_split_shards(paths.clone(), true, Path::new("/tmp")).unwrap();
        let train = select_split_shards(paths, false, Path::new("/tmp")).unwrap();
        assert_eq!(val, vec![PathBuf::from("/tmp/val_shard.tok.bin")]);
        assert_eq!(
            train,
            vec![
                PathBuf::from("/tmp/shard_00000.tok.bin"),
                PathBuf::from("/tmp/z_shard_00001.tok.bin"),
            ]
        );
    }

    #[test]
    fn test_feistel_bijection_and_ddp_disjointness() {
        for &n in &[1u64, 7, 100, 1023, 4096] {
            let p1 = FeistelPerm::new(n, 42, 1);
            let p2 = FeistelPerm::new(n, 99, 1);
            let mut seen = HashSet::with_capacity(n as usize);
            let mut out1 = Vec::with_capacity(n as usize);
            let mut out2 = Vec::with_capacity(n as usize);
            for i in 0..n {
                let v = p1.get(i);
                assert!(v < n);
                assert!(seen.insert(v), "Duplicate {v} for n={n}");
                out1.push(v);
                out2.push(p2.get(i));
            }
            assert_eq!(seen.len(), n as usize);
            if n >= 7 {
                assert_ne!(out1, out2);
            }
        }
    }

    fn write_synthetic_pretok_dir(dir: &Path, dtype_bytes: u32, docs: &[Vec<u32>]) {
        fs::create_dir_all(dir).unwrap();
        let bin_path = dir.join("shard_00000.tok.bin");
        let idx_path = dir.join("shard_00000.tok.idx");
        let mut total_tokens = 0u64;
        let mut offsets = vec![0u64];
        for d in docs {
            total_tokens += d.len() as u64;
            offsets.push(total_tokens);
        }

        let mut bin_data = Vec::new();
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(TOK_BIN_MAGIC);
        hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&dtype_bytes.to_le_bytes());
        hdr[16..20].copy_from_slice(&0u32.to_le_bytes());
        hdr[20..24].copy_from_slice(&100_000u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&total_tokens.to_le_bytes());
        bin_data.extend_from_slice(&hdr);
        for d in docs {
            for &t in d {
                if dtype_bytes == 2 {
                    bin_data.extend_from_slice(&(t as u16).to_le_bytes());
                } else {
                    bin_data.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        fs::write(&bin_path, bin_data).unwrap();

        let mut idx_data = Vec::new();
        let mut ihdr = [0u8; HEADER_LEN];
        ihdr[0..8].copy_from_slice(TOK_IDX_MAGIC);
        ihdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        ihdr[12..16].copy_from_slice(&1u32.to_le_bytes());
        ihdr[16..24].copy_from_slice(&(docs.len() as u64).to_le_bytes());
        ihdr[24..32].copy_from_slice(&total_tokens.to_le_bytes());
        idx_data.extend_from_slice(&ihdr);
        for off in offsets {
            idx_data.extend_from_slice(&off.to_le_bytes());
        }
        fs::write(&idx_path, idx_data).unwrap();
    }

    #[test]
    fn test_pretok_u32_96k_and_snapshot_resume() {
        let tmp = std::env::temp_dir().join("mesosfer_pretok_u32_unit_test");
        let _ = fs::remove_dir_all(&tmp);
        let docs: Vec<Vec<u32>> = (0..64)
            .map(|i| {
                let len = 4 + (i % 15);
                let mut v = vec![98_037u32];
                for k in 1..len {
                    v.push(70_000 + (i * 17 + k) as u32);
                }
                v
            })
            .collect();
        write_synthetic_pretok_dir(&tmp, 4, &docs);

        let mut loader1 = PretokDataLoader::new(&tmp, false, 2, 16, 0, 1, 0, 1, 8, 16, 42).unwrap();
        let mut loader2 = PretokDataLoader::new(&tmp, false, 2, 16, 0, 1, 0, 1, 8, 16, 42).unwrap();
        let mut buf32 = vec![0i32; 2 * 17];
        let mut buf64 = vec![0i64; 2 * 17];

        for _ in 0..3 {
            loader1.fill_next_batch_i32(&mut buf32).unwrap();
            loader2.fill_next_batch_i64(&mut buf64).unwrap();
            for (a, b) in buf32.iter().zip(buf64.iter()) {
                assert_eq!(*a as i64, *b);
            }
        }

        let snap = loader1.export_state();
        let mut expected = vec![0i32; 2 * 17];
        loader1.fill_next_batch_i32(&mut expected).unwrap();

        let mut resumed = PretokDataLoader::new(&tmp, false, 2, 16, 0, 1, 0, 1, 8, 16, 42).unwrap();
        resumed.import_state(&snap).unwrap();
        let mut actual = vec![0i32; 2 * 17];
        resumed.fill_next_batch_i32(&mut actual).unwrap();
        assert_eq!(actual, expected);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sft_bestfit_pad_and_exact_count() {
        let tmp = std::env::temp_dir().join("mesosfer_pretok_sft_unit_test");
        let _ = fs::remove_dir_all(&tmp);
        let bos = 0u32;
        let end_tok = 4u32;
        // Build 30 conversations of length 6..14 (none > row_capacity=17), first 3 tokens unsup
        let docs: Vec<Vec<u32>> = (0..30)
            .map(|i| {
                let len = 6 + (i % 9);
                let mut v = Vec::with_capacity(len);
                v.push(bos | SFT_UNSUP_BIT);
                v.push(1 | SFT_UNSUP_BIT);
                v.push(2 | SFT_UNSUP_BIT);
                for k in 3..(len - 1) {
                    v.push(100 + (i * 13 + k) as u32);
                }
                v.push(end_tok);
                v
            })
            .collect();
        write_synthetic_pretok_dir(&tmp, 4, &docs);

        let mut loader = PretokDataLoader::new(&tmp, false, 2, 16, 0, 1, 0, 1, 8, 12, 42).unwrap();
        let exact_mb = loader.count_sft_micro_batches(1).unwrap();
        assert!(exact_mb > 0);

        let mut buf = vec![0i32; 2 * 17];
        let pad_tok = (bos | SFT_UNSUP_BIT) as i32;
        let mut actual_mb = 0usize;
        let mut saw_pad = false;
        while loader.docs_emitted() < loader.total_docs() {
            loader.fill_next_batch_sft_i32(&mut buf).unwrap();
            actual_mb += 1;
            for r in 0..2 {
                let row = &buf[r * 17..(r + 1) * 17];
                assert_eq!(row[0], pad_tok, "Every SFT row must start with unsupervised BOS");
                if let Some(first_pad) = row.iter().rposition(|&x| x != pad_tok) {
                    assert_eq!(
                        row[first_pad], end_tok as i32,
                        "Non-pad content must end with intact assistant_end (never cropped)"
                    );
                    if first_pad + 1 < 17 {
                        saw_pad = true;
                        assert!(row[first_pad + 1..].iter().all(|&x| x == pad_tok));
                    }
                }
            }
        }
        assert_eq!(actual_mb, exact_mb);
        assert!(saw_pad, "Expected at least one padded tail row");

        // Verify sequential single-pass SFT validation visits every doc exactly once without starvation
        let mut val_loader = PretokDataLoader::new(&tmp, true, 2, 16, 0, 1, 0, 1, 4, 5000, -1).unwrap();
        assert_eq!(val_loader.buffer_size, 30);
        let mut val_batches = 0usize;
        while val_loader.fill_next_batch_sft_val_i32(&mut buf).unwrap() {
            val_batches += 1;
        }
        assert!(val_batches > 0);
        assert_eq!(val_loader.docs_emitted(), 30);

        // Verify export_state / import_state preserves docs_emitted
        let snap = loader.export_state();
        let mut restored = PretokDataLoader::new(&tmp, false, 2, 16, 0, 1, 0, 1, 8, 12, 42).unwrap();
        restored.import_state(&snap).unwrap();
        assert_eq!(restored.docs_emitted(), loader.docs_emitted());

        let _ = fs::remove_dir_all(&tmp);
    }
}
