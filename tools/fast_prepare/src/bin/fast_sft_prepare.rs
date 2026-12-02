//! High-throughput parallel Rust SFT dataset downloader, converter, and Pattern C binary
//! pretokenizer (`fast_sft_prepare`) for Mesosfer.
//!
//! 1. Downloads & converts external HuggingFace SFT datasets in parallel across `--workers`
//!    threads (directly via HF Hub API + Arrow/Parquet/JSONL/JSON decoders, bypassing slow
//!    single-threaded Python `datasets` streaming), caching clean `.jsonl` files in `--cache-dir`.
//! 2. Combines external + local `data/sft/*.jsonl` files with exact epoch multipliers, renders
//!    Mesosfer conversations with `tiktoken-rs` across all CPU cores via Rayon, sets bit 30
//!    (`SFT_UNSUP_BIT = 0x4000_0000`) on `loss_mask == 0` tokens, and writes sharded
//!    `train_sft_XX.tok.bin`/`.tok.idx` + `val_sft_00.tok.bin`/`.tok.idx` ready for
//!    `mesosfer_train --sft-mode 1`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use arrow_array::types::{
    ArrowDictionaryKeyType, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow_array::{
    Array, BinaryArray, BooleanArray, DictionaryArray, FixedSizeListArray, Float32Array,
    Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, LargeBinaryArray, LargeListArray,
    LargeListViewArray, LargeStringArray, ListArray, ListViewArray, MapArray, StringArray,
    StringViewArray, StructArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use bytes::Bytes;
use clap::Parser;
use flate2::read::MultiGzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use regex::Regex;
use reqwest::blocking::Client;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use tiktoken_rs::{CoreBPE, Rank};

const MAX_SFT_CONV_CHARS: usize = 28_000;
const TOK_BIN_MAGIC: &[u8; 8] = b"NCTOKBIN";
const TOK_IDX_MAGIC: &[u8; 8] = b"NCTOKIDX";
const NCTK_MAGIC: &[u8; 4] = b"NCTK";
const FORMAT_VERSION: u32 = 1;
const HEADER_LEN: usize = 32;
const SFT_UNSUP_BIT: u32 = 0x4000_0000;

const FORBIDDEN_SPECIAL_TOKENS: &[&str] = &[
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|think_start|>",
    "<|think_end|>",
    "<|output_start|>",
    "<|output_end|>",
    "<|tool_start|>",
    "<|tool_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|calc_start|>",
    "<|calc_end|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|endoftext|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|end_of_msg|>",
    "<|reserved_special_token_",
];

#[derive(Serialize)]
struct ToolCallPayload<'a> {
    name: &'a str,
    arguments: &'a Value,
}

const DEFAULT_SOURCES: &str = concat!(
    "primus_instruct,primus_reasoning,aquilax_security_reasoning,",
    "cybernative_vuln_dpo,alpaca_gpt4_indonesian,code_feedback,",
    "hermes_func_calling,hermes_glaive_func_calling"
);

#[derive(Parser, Debug)]
#[command(name = "fast_sft_prepare", about = "Parallel Rust SFT downloader + binary pretokenizer")]
struct Args {
    /// Path to Mesosfer repo root containing data/sft/*.jsonl
    #[arg(long)]
    repo_dir: PathBuf,

    /// Persistent cache directory for converted external HF .jsonl files (e.g. Google Drive)
    #[arg(long)]
    cache_dir: PathBuf,

    /// Output directory for masked SFT .tok.bin/.tok.idx shards
    #[arg(long)]
    output_dir: PathBuf,

    /// Path to NCTK tokenizer binary blob exported from tokenizer.pkl
    #[arg(long)]
    tok_blob: PathBuf,

    /// Comma-separated external HuggingFace SFT source names
    #[arg(long, default_value = DEFAULT_SOURCES)]
    sources: String,

    /// Include 1 epoch of local legacy alpaca_indonesian_sft.jsonl (disabled by default in Clean SFT v2)
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    include_alpaca_id: bool,

    /// Max sequence length for SFT conversations (filters len <= max_seq_len + 1)
    #[arg(long, default_value_t = 8192)]
    max_seq_len: usize,

    /// Number of parallel HTTP download / parse worker threads (keep <=4-6 to avoid HF 429)
    #[arg(long, default_value_t = 4)]
    workers: usize,

    /// Number of strided output train shards
    #[arg(long, default_value_t = 8)]
    train_shards: usize,
}

#[derive(Clone, Copy, Debug)]
enum Fmt {
    Messages,
    DpoToSft,
    SystemUserAssistant,
    InstructionAnswer,
    Alpaca,
    Auto,
    AquilaxReasoning,
    FunctionCalling,
    ReasoningTrace,
    ShareGptToolCalls,
    OpenAiToolCalls,
}

#[derive(Clone, Debug)]
struct SourceSpec {
    name: &'static str,
    hf_name: &'static str,
    hf_subset: Option<&'static str>,
    revision: Option<&'static str>,
    split: &'static str,
    data_files: &'static [&'static str],
    fmt: Fmt,
    output_file: &'static str,
    max_rows: usize,
    gated: bool,
    epochs: usize,
}

fn source_registry() -> Vec<SourceSpec> {
    vec![
        SourceSpec {
            name: "primus_instruct",
            hf_name: "trendmicro-ailab/Primus-Instruct",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "primus_instruct.jsonl",
            max_rows: 10_000,
            gated: true,
            epochs: 2,
        },
        SourceSpec {
            name: "primus_reasoning",
            hf_name: "trendmicro-ailab/Primus-Reasoning",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "primus_reasoning.jsonl",
            max_rows: 10_000,
            gated: true,
            epochs: 2,
        },
        SourceSpec {
            name: "aquilax_security_reasoning",
            hf_name: "tuandunghcmut/AquilaX-AI-security-assistant-reasoning",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::AquilaxReasoning,
            output_file: "aquilax_security_reasoning_sft.jsonl",
            max_rows: 10_000,
            gated: true,
            epochs: 1,
        },
        SourceSpec {
            name: "vyber_cybersec",
            hf_name: "Vyber07/cyber-security",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[
                "220426-CyberSec-Dataset_escaped.jsonl",
                "vulnerability-intelligence/Cybersecurity-ShareGPT.jsonl",
                "code_train.jsonl",
            ],
            fmt: Fmt::Auto,
            output_file: "vyber_cybersec_sft.jsonl",
            max_rows: 100_000,
            gated: true,
            epochs: 1,
        },
        SourceSpec {
            name: "cybernative_vuln_dpo",
            hf_name: "CyberNative/Code_Vulnerability_Security_DPO",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::DpoToSft,
            output_file: "cybernative_vuln_dpo_sft.jsonl",
            max_rows: 10_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "tiamz_cybersec",
            hf_name: "Tiamz/cybersecurity-instruction-dataset",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::InstructionAnswer,
            output_file: "tiamz_cybersec_sft.jsonl",
            max_rows: 15_000,
            gated: false,
            epochs: 2,
        },
        SourceSpec {
            name: "trendyol_cyber_sft",
            hf_name: "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::SystemUserAssistant,
            output_file: "trendyol_cyber_sft.jsonl",
            max_rows: 30_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "hermes_func_calling",
            hf_name: "NousResearch/hermes-function-calling-v1",
            hf_subset: Some("func_calling"),
            revision: Some("refs/convert/parquet"),
            split: "train",
            data_files: &[],
            fmt: Fmt::ShareGptToolCalls,
            output_file: "hermes_func_calling_sft.jsonl",
            max_rows: 4_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "hermes_glaive_func_calling",
            hf_name: "NousResearch/hermes-function-calling-v1",
            hf_subset: Some("glaive_func_calling"),
            revision: Some("refs/convert/parquet"),
            split: "train",
            data_files: &[],
            fmt: Fmt::ShareGptToolCalls,
            output_file: "hermes_glaive_func_calling_sft.jsonl",
            max_rows: 5_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "kimi_k3_traces",
            hf_name: "greghavens/kimi-k3-coding-and-debugging-traces",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::OpenAiToolCalls,
            output_file: "kimi_k3_traces_sft.jsonl",
            max_rows: 5_000,
            gated: false,
            epochs: 4,
        },
        SourceSpec {
            name: "code_feedback",
            hf_name: "m-a-p/Code-Feedback",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "code_feedback_sft.jsonl",
            max_rows: 7_500,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "openhermes",
            hf_name: "teknium/OpenHermes-2.5",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "openhermes_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "ultrachat",
            hf_name: "HuggingFaceH4/ultrachat_200k",
            hf_subset: None,
            revision: None,
            split: "train_sft",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "ultrachat_sft.jsonl",
            max_rows: 100_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "alpaca_indonesian",
            hf_name: "ilhamfadheel/alpaca-cleaned-indonesian",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Alpaca,
            output_file: "alpaca_indonesian_sft.jsonl",
            max_rows: 55_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "alpaca_gpt4_indonesian",
            hf_name: "FreedomIntelligence/alpaca-gpt4-indonesian",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Auto,
            output_file: "alpaca_gpt4_indonesian_sft.jsonl",
            max_rows: 7_500,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "magpie_reasoning_sft",
            hf_name: "Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::InstructionAnswer,
            output_file: "magpie_reasoning_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "open_thoughts_sft",
            hf_name: "open-thoughts/OpenThoughts-114k",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Messages,
            output_file: "open_thoughts_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "nist_cybersec",
            hf_name: "ethanolivertroy/nist-cybersecurity-training",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &["train.jsonl"],
            fmt: Fmt::Auto,
            output_file: "nist_cybersec_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "fenrir_v2",
            hf_name: "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Auto,
            output_file: "fenrir_v2_sft.jsonl",
            max_rows: 20_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "numinamath_cot",
            hf_name: "AI-MO/NuminaMath-CoT",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::Auto,
            output_file: "numinamath_cot_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "xlam_function_calling",
            hf_name: "Salesforce/xlam-function-calling-60k",
            hf_subset: None,
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::FunctionCalling,
            output_file: "xlam_function_calling_sft.jsonl",
            max_rows: 20_000,
            gated: true,
            epochs: 2,
        },
        SourceSpec {
            name: "cot_collection",
            hf_name: "kaist-ai/CoT-Collection",
            hf_subset: Some("default"),
            revision: Some("refs/convert/parquet"),
            split: "train",
            data_files: &[],
            fmt: Fmt::ReasoningTrace,
            output_file: "cot_collection_sft.jsonl",
            max_rows: 50_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "qyrou_reasoning",
            hf_name: "Qyrou/reasoning-corpus-4K-5M-v1",
            hf_subset: None,
            revision: Some("refs/convert/parquet"),
            split: "train",
            data_files: &[],
            fmt: Fmt::ReasoningTrace,
            output_file: "qyrou_reasoning_sft.jsonl",
            max_rows: 8_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "nemotron_agentic_tool_calling",
            hf_name: "nvidia/Nemotron-SFT-Agentic-v4",
            hf_subset: None,
            revision: None,
            split: "tool_calling",
            data_files: &[],
            fmt: Fmt::OpenAiToolCalls,
            output_file: "nemotron_agentic_tool_calling_sft.jsonl",
            max_rows: 2_000,
            gated: false,
            epochs: 1,
        },
        SourceSpec {
            name: "nemotron_agentic_knowledge",
            hf_name: "nvidia/Nemotron-SFT-Agentic-v4",
            hf_subset: None,
            revision: None,
            split: "knowledge_agent",
            data_files: &[],
            fmt: Fmt::OpenAiToolCalls,
            output_file: "nemotron_agentic_knowledge_sft.jsonl",
            max_rows: 25_000,
            gated: false,
            epochs: 1,
        },
    ]
}

// =============================================================================
// Canonical Mesosfer SFT Message Schema
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
enum MsgContent {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Message {
    role: String,
    content: MsgContent,
}

struct ConvertersRegex {
    think_prefix: Regex,
    think_only: Regex,
    tool_call_tag: Regex,
    tool_resp_tag: Regex,
}

impl ConvertersRegex {
    fn new() -> Self {
        Self {
            think_prefix: Regex::new(
                r"(?s)^\s*(?:<think>|<thinking>|<\|begin_of_thought\|>|<\|reserved_special_token_0\|>)\s*(.*?)\s*(?:</think>|</thinking>|<\|end_of_thought\|>|<\|reserved_special_token_1\|>)\s*(.+)$",
            )
            .unwrap(),
            think_only: Regex::new(
                r"(?s)^\s*(?:<think>|<thinking>|<\|begin_of_thought\|>|<\|reserved_special_token_0\|>)\s*(.*?)\s*(?:</think>|</thinking>|<\|end_of_thought\|>|<\|reserved_special_token_1\|>)\s*$",
            )
            .unwrap(),
            tool_call_tag: Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").unwrap(),
            tool_resp_tag: Regex::new(r"(?i)</?tool_response>").unwrap(),
        }
    }
}

fn normalize_assistant_thinking(content: MsgContent, re: &ConvertersRegex) -> MsgContent {
    match content {
        MsgContent::Text(s) => {
            if let Some(cap) = re.think_prefix.captures(&s) {
                let think_txt = cap[1].trim();
                let ans_txt = cap[2].trim();
                if !think_txt.is_empty() && !ans_txt.is_empty() {
                    return MsgContent::Parts(vec![
                        Part { kind: "think".into(), text: think_txt.to_string() },
                        Part { kind: "text".into(), text: ans_txt.to_string() },
                    ]);
                }
                let chosen = if !ans_txt.is_empty() { ans_txt } else { think_txt };
                return MsgContent::Text(chosen.to_string());
            }
            MsgContent::Text(s.trim().to_string())
        }
        MsgContent::Parts(parts) => {
            let mut out = Vec::with_capacity(parts.len() + 1);
            for p in parts {
                if p.kind == "text" {
                    let pt = p.text.trim();
                    if let Some(cap) = re.think_only.captures(pt) {
                        let t = cap[1].trim();
                        if !t.is_empty() {
                            out.push(Part { kind: "think".into(), text: t.to_string() });
                            continue;
                        }
                    }
                    if let Some(cap) = re.think_prefix.captures(pt) {
                        let t = cap[1].trim();
                        let a = cap[2].trim();
                        if !t.is_empty() && !a.is_empty() {
                            out.push(Part { kind: "think".into(), text: t.to_string() });
                            out.push(Part { kind: "text".into(), text: a.to_string() });
                            continue;
                        }
                    }
                }
                out.push(p);
            }
            MsgContent::Parts(out)
        }
    }
}

fn conversation_char_len(msgs: &[Message]) -> usize {
    msgs.iter()
        .map(|m| match &m.content {
            MsgContent::Text(s) => s.chars().count(),
            MsgContent::Parts(ps) => ps.iter().map(|p| p.text.chars().count()).sum(),
        })
        .sum()
}

fn contains_special_token_leak(s: &str) -> bool {
    if !s.contains("<|") {
        return false;
    }
    FORBIDDEN_SPECIAL_TOKENS.iter().any(|tok| s.contains(tok))
}

fn has_repetition_loop(s: &str) -> bool {
    // 1. 4+ consecutive identical >=20-char lines
    let mut prev_line = "";
    let mut line_run = 0usize;
    for raw in s.lines() {
        let line = raw.trim();
        if line.chars().count() >= 20 && line == prev_line {
            line_run += 1;
            if line_run >= 4 {
                return true;
            }
        } else {
            prev_line = line;
            line_run = 1;
        }
    }

    // 2. >=24-byte substring repeated >=5x consecutively (zero-allocation anchor scan)
    let b = s.as_bytes();
    if b.len() < 120 {
        return false;
    }
    let mut p = 0usize;
    while p + 120 <= b.len() {
        let needle = &b[p..p + 24];
        let search_end = (p + 280).min(b.len());
        if search_end >= p + 48 {
            let hay = &b[p + 24..search_end];
            for off in 0..=hay.len().saturating_sub(24) {
                if hay[off..off + 4] == needle[0..4] && &hay[off..off + 24] == needle {
                    let period = 24 + off;
                    let mut start = p;
                    let mut back = 0usize;
                    while start > 0
                        && back < 24
                        && start + period <= b.len()
                        && b[start - 1] == b[start - 1 + period]
                    {
                        start -= 1;
                        back += 1;
                    }
                    if start + 5 * period <= b.len()
                        && b[start..start + 4 * period] == b[start + period..start + 5 * period]
                    {
                        return true;
                    }
                }
            }
        }
        p += 24;
    }
    false
}

fn is_valid_conversation(msgs: &[Message]) -> bool {
    if msgs.len() < 2 {
        return false;
    }
    let start_idx = if msgs[0].role == "system" {
        match &msgs[0].content {
            MsgContent::Text(s) if !s.trim().is_empty() && !contains_special_token_leak(s) => 1,
            _ => return false,
        }
    } else {
        0
    };
    let body = &msgs[start_idx..];
    if body.len() < 2 || body.len() % 2 != 0 {
        return false;
    }
    for (i, m) in body.iter().enumerate() {
        let expected = if i % 2 == 0 { "user" } else { "assistant" };
        if m.role != expected {
            return false;
        }
        match &m.content {
            MsgContent::Text(s) => {
                if s.trim().is_empty() || contains_special_token_leak(s) {
                    return false;
                }
                if expected == "assistant" && has_repetition_loop(s) {
                    return false;
                }
            }
            MsgContent::Parts(ps) => {
                if expected == "user" || ps.is_empty() {
                    return false;
                }
                let mut has_supervised = false;
                let mut prev_tool: Option<&str> = None;
                for p in ps {
                    if !matches!(p.kind.as_str(), "text" | "think" | "tool" | "tool_output") {
                        return false;
                    }
                    if contains_special_token_leak(&p.text) {
                        return false;
                    }
                    if matches!(p.kind.as_str(), "text" | "think" | "tool") {
                        let t = p.text.trim();
                        if t.is_empty() || has_repetition_loop(&p.text) {
                            return false;
                        }
                        has_supervised = true;
                        if p.kind == "tool" {
                            if prev_tool == Some(t) {
                                return false;
                            }
                            prev_tool = Some(t);
                        } else if p.kind == "text" {
                            prev_tool = None;
                        }
                    }
                }
                if !has_supervised || !matches!(ps.last().unwrap().kind.as_str(), "text" | "tool") {
                    return false;
                }
            }
        }
    }
    true
}

const AGENTIC_CONTAMINATION_PATTERNS: &[&str] = &[
    // Internal Mesosfer repo / harness / host path leaks
    "mesosfer/",
    "Mesosfer-harness",
    "Mesosfer-Vault",
    "Mesosfer-AI",
    "scripts/chat/",
    "scripts/base/",
    "scripts/data/",
    "tools/fast_prepare",
    "tools/rust_trainer",
    ".agents/",
    ".gemini/",
    "Users\\Lenovo",
    "Users/Lenovo",
    "Obsidian Vault",
    "chat_history_distilled_sft",
    // Windows PowerShell cmdlets & Windows paths incompatible with Linux /bin/sh
    "Get-Content",
    "Get-ChildItem",
    "Set-Location",
    "Test-Path",
    "Remove-Item",
    "Select-String",
    "Write-Host",
    "New-Item",
    "Copy-Item",
    "Move-Item",
    "Invoke-WebRequest",
    "Invoke-RestMethod",
    "Start-Process",
    "Stop-Process",
    "Out-File",
    "ForEach-Object",
    "Where-Object",
    "$env:",
    "C:\\",
    "c:\\",
];

fn has_agentic_transcript_contamination(msgs: &[Message]) -> bool {
    for m in msgs {
        match &m.content {
            MsgContent::Text(s) => {
                if AGENTIC_CONTAMINATION_PATTERNS.iter().any(|p| s.contains(p)) {
                    return true;
                }
            }
            MsgContent::Parts(ps) => {
                for part in ps {
                    if AGENTIC_CONTAMINATION_PATTERNS.iter().any(|p| part.text.contains(p)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn ends_cleanly_str(s: &str) -> bool {
    s.trim_end()
        .chars()
        .last()
        .map(|c| matches!(c, '.' | '!' | '?' | '`' | ')' | ']' | '}' | '"' | '\'' | '|' | '>'))
        .unwrap_or(false)
}

fn has_clean_ending(msgs: &[Message]) -> bool {
    for m in msgs {
        if m.role != "assistant" {
            continue;
        }
        match &m.content {
            MsgContent::Text(s) => {
                if !ends_cleanly_str(s) {
                    return false;
                }
            }
            MsgContent::Parts(ps) => {
                if let Some(last) = ps.last() {
                    if last.kind == "text" && !ends_cleanly_str(&last.text) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn format_single_tool_spec(item: &Value) -> Option<String> {
    let to = item.as_object()?;
    let fn_obj = to.get("function").and_then(|f| f.as_object()).unwrap_or(to);
    let name = fn_obj.get("name").and_then(|v| v.as_str())?.trim();
    if name.is_empty() {
        return None;
    }
    let raw_desc = fn_obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let desc_collapsed: String = raw_desc.split_whitespace().collect::<Vec<_>>().join(" ");
    let desc = if desc_collapsed.chars().count() > 160 {
        let mut t: String = desc_collapsed.chars().take(157).collect();
        t.push_str("...");
        t
    } else {
        desc_collapsed
    };
    let arg_keys: Vec<&str> = fn_obj
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(|p| p.as_object())
        .map(|props| props.keys().map(String::as_str).collect())
        .unwrap_or_default();

    let mut line = format!("- {name}");
    if !desc.is_empty() {
        line.push_str(": ");
        line.push_str(&desc);
    }
    if !arg_keys.is_empty() {
        line.push_str(" (arguments: ");
        line.push_str(&arg_keys.join(", "));
        line.push(')');
    }
    Some(line)
}

fn parse_hermes_tools_xml_block(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stream_ok = true;
    for res in serde_json::Deserializer::from_str(trimmed).into_iter::<Value>() {
        match res {
            Ok(Value::Array(arr)) => {
                for item in &arr {
                    if let Some(l) = format_single_tool_spec(item) {
                        out.push(l);
                    }
                }
            }
            Ok(val @ Value::Object(_)) => {
                if let Some(l) = format_single_tool_spec(&val) {
                    out.push(l);
                }
            }
            Ok(_) => {}
            Err(_) => {
                stream_ok = false;
                break;
            }
        }
    }
    if stream_ok && !out.is_empty() {
        return out;
    }
    out.clear();
    for line in trimmed.lines() {
        let l = line.trim().trim_end_matches(',');
        if l.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(l) {
            if let Some(formatted) = format_single_tool_spec(&val) {
                out.push(formatted);
            }
        }
    }
    out
}

/// Rewrites NousResearch Hermes `<tools>...</tools>` XML boilerplate in the first user turn
/// into Mesosfer's canonical `<query>\n\nAvailable tools:\n- <name>: <desc> (arguments: ...)` format
/// while preserving all candidate/distractor tools.
fn normalize_hermes_tools_prompt(msgs: &mut [Message]) {
    let Some(first_user) = msgs.iter_mut().find(|m| m.role == "user") else {
        return;
    };
    let MsgContent::Text(ref mut s) = first_user.content else {
        return;
    };
    // Skip empty prose example tags such as `within <tools></tools> XML tags`
    let mut search_from = 0usize;
    let mut found: Option<(usize, Vec<String>)> = None;
    let mut empty_array_close: Option<usize> = None;
    while let Some(rel_open) = s[search_from..].find("<tools>") {
        let inner_start = search_from + rel_open + "<tools>".len();
        let Some(rel_close) = s[inner_start..].find("</tools>") else {
            break;
        };
        let close_idx = inner_start + rel_close;
        let inner = &s[inner_start..close_idx];
        let parsed = parse_hermes_tools_xml_block(inner);
        if !parsed.is_empty() {
            found = Some((close_idx, parsed));
            break;
        }
        if inner.trim() == "[]" {
            empty_array_close = Some(close_idx);
        }
        search_from = close_idx + "</tools>".len();
    }

    let (close_idx, tool_lines) = if let Some(pair) = found {
        pair
    } else if let Some(c_idx) = empty_array_close {
        (c_idx, Vec::new())
    } else {
        return;
    };

    let after_tools = &s[close_idx + "</tools>".len()..];
    let query_raw = if let Some(tc_end) = after_tools.rfind("</tool_call>") {
        after_tools[tc_end + "</tool_call>".len()..].trim()
    } else if let Some(split_idx) = after_tools.find("\n\n") {
        let head = after_tools[..split_idx].trim();
        let tail = after_tools[split_idx + 2..].trim();
        let is_boilerplate = head.contains("pydantic")
            || head.contains("For each function call")
            || head.contains("Use the following")
            || head.contains("json schema");
        if is_boilerplate && !tail.is_empty() {
            tail
        } else {
            after_tools.trim()
        }
    } else {
        after_tools.trim()
    };

    if query_raw.is_empty() {
        return;
    }
    if tool_lines.is_empty() {
        *s = query_raw.to_string();
    } else {
        *s = format!("{query_raw}\n\nAvailable tools:\n{}", tool_lines.join("\n"));
    }
}

fn ensure_tool_schema_in_prompt(msgs: &mut [Message]) {
    let mut tools: Vec<(String, Vec<String>)> = Vec::new();
    for m in msgs.iter() {
        if m.role != "assistant" {
            continue;
        }
        if let MsgContent::Parts(ps) = &m.content {
            for p in ps {
                if p.kind == "tool" {
                    if let Ok(v) = serde_json::from_str::<Value>(&p.text) {
                        if let Some(name) = v.get("name").and_then(|x| x.as_str()).map(str::trim) {
                            if name.is_empty() {
                                continue;
                            }
                            let entry = if let Some(pos) = tools.iter().position(|(n, _)| n == name) {
                                &mut tools[pos].1
                            } else {
                                tools.push((name.to_string(), Vec::new()));
                                &mut tools.last_mut().unwrap().1
                            };
                            if let Some(args_obj) = v.get("arguments").and_then(|a| a.as_object()) {
                                for k in args_obj.keys() {
                                    if !entry.iter().any(|existing| existing == k) {
                                        entry.push(k.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if tools.is_empty() {
        return;
    }

    let check_len = if msgs.first().map(|m| m.role == "system").unwrap_or(false) {
        msgs.len().min(2)
    } else {
        msgs.len().min(1)
    };
    let already_declared = msgs[..check_len].iter().any(|m| match &m.content {
        MsgContent::Text(s) => s.contains("Available tools:"),
        MsgContent::Parts(ps) => ps.iter().any(|p| p.text.contains("Available tools:")),
    });
    if already_declared {
        return;
    }

    if let Some(first_user) = msgs.iter_mut().find(|m| m.role == "user") {
        if let MsgContent::Text(s) = &mut first_user.content {
            s.push_str("\n\nAvailable tools:\n");
            for (idx, (name, arg_keys)) in tools.iter().enumerate() {
                if idx > 0 {
                    s.push('\n');
                }
                s.push_str("- ");
                s.push_str(name);
                if !arg_keys.is_empty() {
                    s.push_str(" (arguments: ");
                    s.push_str(&arg_keys.join(", "));
                    s.push(')');
                }
            }
        }
    }
}

fn sanitize_and_validate(
    mut msgs: Vec<Message>,
    re: &ConvertersRegex,
    apply_char_cap: bool,
) -> Option<Vec<Message>> {
    for m in &mut msgs {
        if m.role == "assistant" {
            let old = std::mem::replace(&mut m.content, MsgContent::Text(String::new()));
            let norm = normalize_assistant_thinking(old, re);
            m.content = match norm {
                MsgContent::Parts(parts) => {
                    let mut out: Vec<Part> = Vec::with_capacity(parts.len());
                    for mut p in parts {
                        if p.kind == "think" {
                            if let Some(prev) = out.last_mut() {
                                if prev.kind == "think" {
                                    prev.text = format!("{}\n\n{}", prev.text.trim_end(), p.text.trim_start());
                                    continue;
                                }
                            }
                        } else if p.kind == "tool" {
                            let trimmed = p.text.trim();
                            if trimmed.starts_with('{') {
                                p = parse_tool_part(trimmed)?;
                            }
                        }
                        out.push(p);
                    }
                    MsgContent::Parts(out)
                }
                other => other,
            };
        }
    }
    if !is_valid_conversation(&msgs) {
        return None;
    }
    normalize_hermes_tools_prompt(&mut msgs);
    let has_corrupt_tool_prompt = msgs.iter().any(|m| {
        m.role == "user"
            && match &m.content {
                MsgContent::Text(s) => {
                    s.contains("<tools>")
                        || s.contains("</tools>")
                        || s.contains("<tool_call>")
                        || s.matches("Available tools:").count() > 1
                }
                MsgContent::Parts(ps) => ps.iter().any(|p| {
                    p.text.contains("<tools>")
                        || p.text.contains("</tools>")
                        || p.text.contains("<tool_call>")
                        || p.text.matches("Available tools:").count() > 1
                }),
            }
    });
    if has_corrupt_tool_prompt {
        return None;
    }
    ensure_tool_schema_in_prompt(&mut msgs);
    if apply_char_cap && conversation_char_len(&msgs) > MAX_SFT_CONV_CHARS {
        return None;
    }
    Some(msgs)
}

// =============================================================================
// Schema Converters (Exact Parity with scripts/data/download_sft_data.py)
// =============================================================================

fn normalize_role(r: &str) -> Option<&'static str> {
    match r.trim().to_ascii_lowercase().as_str() {
        "user" | "human" => Some("user"),
        "assistant" | "gpt" | "bot" | "model" => Some("assistant"),
        _ => None,
    }
}

fn get_str<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn get_str_any<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(|v| v.as_str()) {
            return Some(s);
        }
    }
    None
}

fn get_non_null_array<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Vec<Value>> {
    for &k in keys {
        if let Some(Value::Array(arr)) = obj.get(k) {
            return Some(arr);
        }
    }
    None
}

fn extract_messages_array(obj: &Map<String, Value>) -> Option<&Vec<Value>> {
    for key in ["messages", "conversations", "conversation", "dialogue"] {
        if let Some(Value::Array(arr)) = obj.get(key) {
            if arr.len() >= 2 {
                return Some(arr);
            }
        }
    }
    None
}

fn convert_raw_messages(raw: &[Value]) -> Option<Vec<Message>> {
    let mut out = Vec::new();
    for item in raw {
        let obj = item.as_object()?;
        let role_raw = get_str(obj, &["role", "from"]).unwrap_or("");
        let role = match normalize_role(role_raw) {
            Some(r) => r,
            None => continue,
        };
        let content = get_str(obj, &["content", "value", "text"]).unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        out.push(Message {
            role: role.to_string(),
            content: MsgContent::Text(content.to_string()),
        });
    }
    if out.len() < 2 {
        return None;
    }
    for (i, m) in out.iter().enumerate() {
        let exp = if i % 2 == 0 { "user" } else { "assistant" };
        if m.role != exp {
            return None;
        }
    }
    Some(out)
}

fn convert_messages(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let raw = extract_messages_array(obj)?;
    convert_raw_messages(raw)
}

fn convert_dpo_to_sft(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    if let Some(arr) = get_non_null_array(obj, &["chosen", "accepted", "response"]) {
        return convert_raw_messages(arr);
    }
    let prompt = get_str(obj, &["prompt", "instruction", "question"])?;
    let chosen_raw = get_str(obj, &["chosen", "accepted", "response"])?.trim();
    let chosen = if chosen_raw.starts_with("```") {
        if let Some(vuln) = get_str(obj, &["vulnerability"]) {
            format!("Security consideration ({}):\n\n{}", vuln.trim(), chosen_raw)
        } else {
            chosen_raw.to_string()
        }
    } else {
        chosen_raw.to_string()
    };
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(prompt.trim().into()) },
        Message { role: "assistant".into(), content: MsgContent::Text(chosen) },
    ])
}

fn convert_system_user_assistant(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let user = get_str(obj, &["user", "instruction", "question"])?;
    let assistant = get_str(obj, &["assistant", "response", "output"])?;
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(user.trim().into()) },
        Message { role: "assistant".into(), content: MsgContent::Text(assistant.trim().into()) },
    ])
}

fn convert_instruction_answer(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let instr = get_str(
        obj,
        &["instruction", "Instruction", "question", "Question", "input", "Input", "problem"],
    )?;
    let ans = get_str(
        obj,
        &["answer", "Answer", "output", "Output", "response", "Response", "solution"],
    )?;
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(instr.trim().into()) },
        Message { role: "assistant".into(), content: MsgContent::Text(ans.trim().into()) },
    ])
}

fn convert_alpaca(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let instr = get_str(obj, &["instruction", "Instruction"])?;
    let out = get_str(obj, &["output", "Output"])?;
    let inp = get_str(obj, &["input", "Input"]).unwrap_or("");
    let user_content = if !inp.trim().is_empty() {
        format!("{}\n\nInput:\n{}", instr.trim(), inp.trim())
    } else {
        instr.trim().to_string()
    };
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(user_content) },
        Message { role: "assistant".into(), content: MsgContent::Text(out.trim().into()) },
    ])
}

fn convert_aquilax_reasoning(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let Some(raw) = extract_messages_array(obj) else {
        return convert_reasoning_trace(obj).or_else(|| convert_instruction_answer(obj));
    };
    let mut out = Vec::new();
    for item in raw {
        let m = item.as_object()?;
        let role_raw = get_str(m, &["role", "from"]).unwrap_or("");
        let role = match normalize_role(role_raw) {
            Some(r) => r,
            None => continue,
        };
        let content = get_str(m, &["content", "value", "text"]).unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        if role == "assistant" && content.contains("<|reserved_special_token_0|>") {
            let mut split = content.splitn(2, "<|reserved_special_token_1|>");
            let reasoning = split
                .next()
                .unwrap_or("")
                .replace("<|reserved_special_token_0|>", "")
                .trim()
                .to_string();
            let answer = split.next().unwrap_or("").trim().to_string();
            if !reasoning.is_empty() && !answer.is_empty() {
                out.push(Message {
                    role: "assistant".into(),
                    content: MsgContent::Parts(vec![
                        Part { kind: "think".into(), text: reasoning },
                        Part { kind: "text".into(), text: answer },
                    ]),
                });
            } else {
                let txt = if !answer.is_empty() { answer } else { reasoning };
                if !txt.is_empty() {
                    out.push(Message { role: "assistant".into(), content: MsgContent::Text(txt) });
                }
            }
        } else {
            out.push(Message {
                role: role.into(),
                content: MsgContent::Text(content.to_string()),
            });
        }
    }
    if out.len() < 2 {
        return None;
    }
    for (i, m) in out.iter().enumerate() {
        if m.role != if i % 2 == 0 { "user" } else { "assistant" } {
            return None;
        }
    }
    Some(out)
}

fn maybe_parse_json(v: Option<&Value>) -> Option<Value> {
    match v? {
        Value::String(s) => serde_json::from_str::<Value>(s).ok(),
        other => Some(other.clone()),
    }
}

fn convert_function_calling(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let query = obj.get("query").and_then(|v| v.as_str())?.trim();
    if query.is_empty() {
        return None;
    }
    let answers_val = maybe_parse_json(obj.get("answers"))?;
    let answers = answers_val.as_array()?;
    if answers.is_empty() {
        return None;
    }
    let mut user_content = query.to_string();
    if let Some(Value::Array(tools)) = maybe_parse_json(obj.get("tools")) {
        let mut lines = Vec::new();
        for t in tools {
            if let Some(line) = format_single_tool_spec(&t) {
                lines.push(line);
            }
        }
        if !lines.is_empty() {
            user_content = format!("{user_content}\n\nAvailable tools:\n{}", lines.join("\n"));
        }
    }
    let mut parts = Vec::new();
    for ans in answers {
        if let Some(ao) = ans.as_object() {
            if let Some(name) = ao.get("name").and_then(|v| v.as_str()) {
                let name = name.trim();
                if name.is_empty() {
                    continue;
                }
                let args = ao
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new()));
                let call = ToolCallPayload { name, arguments: &args };
                parts.push(Part {
                    kind: "tool".into(),
                    text: serde_json::to_string(&call).ok()?,
                });
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(user_content) },
        Message { role: "assistant".into(), content: MsgContent::Parts(parts) },
    ])
}

fn convert_reasoning_trace(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    const FIELDS: [(&str, &str, &str); 4] = [
        ("source", "rationale", "target"),
        ("user", "thought_trace", "assistant"),
        ("question", "reasoning", "answer"),
        ("instruction", "thinking", "output"),
    ];
    for (pk, rk, ak) in FIELDS {
        if let (Some(p), Some(a)) = (
            obj.get(pk).and_then(|v| v.as_str()),
            obj.get(ak).and_then(|v| v.as_str()),
        ) {
            let p = p.trim();
            let a = a.trim();
            if p.is_empty() || a.is_empty() {
                continue;
            }
            let r = obj.get(rk).and_then(|v| v.as_str()).unwrap_or("").trim();
            let content = if !r.is_empty() {
                MsgContent::Parts(vec![
                    Part { kind: "think".into(), text: r.to_string() },
                    Part { kind: "text".into(), text: a.to_string() },
                ])
            } else {
                MsgContent::Text(a.to_string())
            };
            return Some(vec![
                Message { role: "user".into(), content: MsgContent::Text(p.to_string()) },
                Message { role: "assistant".into(), content },
            ]);
        }
    }
    None
}

fn flush_parts(parts: &mut Vec<Part>, out: &mut Vec<Message>) {
    if parts.is_empty() {
        return;
    }
    let taken = std::mem::take(parts);
    let content = if taken.len() == 1 && taken[0].kind == "text" {
        MsgContent::Text(taken.into_iter().next().unwrap().text)
    } else {
        MsgContent::Parts(taken)
    };
    out.push(Message { role: "assistant".into(), content });
}

fn parse_tool_part(payload: &str) -> Option<Part> {
    let v: Value = serde_json::from_str(payload).ok()?;
    let obj = v.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let args = match obj.get("arguments") {
        None => Value::Object(Map::new()),
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(_) => return None,
    };
    let call = ToolCallPayload { name, arguments: &args };
    Some(Part {
        kind: "tool".into(),
        text: serde_json::to_string(&call).ok()?,
    })
}

fn convert_sharegpt_tool_calls(obj: &Map<String, Value>, re: &ConvertersRegex) -> Option<Vec<Message>> {
    let convs = obj.get("conversations")?.as_array()?;
    if convs.is_empty() {
        return None;
    }
    let mut messages = Vec::new();
    let mut parts: Vec<Part> = Vec::new();
    let mut pending_sys = String::new();

    for turn in convs {
        let to = turn.as_object()?;
        let role = get_str(to, &["from", "role"])?;
        let value = match get_str_any(to, &["value", "content"]) {
            Some(s) => s,
            None => continue,
        };
        match role {
            "system" => pending_sys = value.trim().to_string(),
            "human" | "user" => {
                flush_parts(&mut parts, &mut messages);
                let mut text = value.trim().to_string();
                if !pending_sys.is_empty() {
                    text = format!("{pending_sys}\n\n{text}");
                    pending_sys.clear();
                }
                messages.push(Message { role: "user".into(), content: MsgContent::Text(text) });
            }
            "gpt" | "assistant" => {
                let mut last = 0usize;
                for cap in re.tool_call_tag.captures_iter(value) {
                    let m = cap.get(0).unwrap();
                    let pre = value[last..m.start()].trim();
                    if !pre.is_empty() {
                        parts.push(Part { kind: "text".into(), text: pre.to_string() });
                    }
                    let tp = parse_tool_part(&cap[1])?;
                    parts.push(tp);
                    last = m.end();
                }
                let tail = value[last..].trim();
                if !tail.is_empty() {
                    parts.push(Part { kind: "text".into(), text: tail.to_string() });
                }
            }
            "tool" | "observation" => {
                if parts.is_empty() {
                    return None;
                }
                let cleaned = re.tool_resp_tag.replace_all(value, "").trim().to_string();
                parts.push(Part { kind: "tool_output".into(), text: cleaned });
            }
            _ => return None,
        }
    }
    flush_parts(&mut parts, &mut messages);
    if messages.len() < 2 || messages[0].role != "user" {
        return None;
    }
    for (i, m) in messages.iter().enumerate() {
        if m.role != if i % 2 == 0 { "user" } else { "assistant" } {
            return None;
        }
    }
    Some(messages)
}

fn format_top_level_tools(v: Option<&Value>) -> String {
    let Some(val) = maybe_parse_json(v) else {
        return String::new();
    };
    let Some(arr) = val.as_array() else {
        return String::new();
    };
    let mut lines = Vec::new();
    for item in arr {
        if let Some(line) = format_single_tool_spec(item) {
            lines.push(line);
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("Available tools:\n{}", lines.join("\n"))
    }
}

fn convert_openai_tool_calls(obj: &Map<String, Value>) -> Option<Vec<Message>> {
    let msgs = obj.get("messages")?.as_array()?;
    if msgs.is_empty() {
        return None;
    }
    let mut pending_ctx: Vec<String> = Vec::new();
    let tools_hdr = format_top_level_tools(obj.get("tools"));
    let mut out: Vec<Message> = Vec::new();
    let mut parts: Vec<Part> = Vec::new();

    for item in msgs {
        let m = item.as_object()?;
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let content = m.get("content").and_then(|v| v.as_str());
        match role {
            "system" => {
                if let Some(c) = content {
                    let t = c.trim();
                    if !t.is_empty() {
                        pending_ctx.push(t.to_string());
                    }
                }
            }
            "user" => {
                flush_parts(&mut parts, &mut out);
                let c = content?.trim();
                if c.is_empty() {
                    return None;
                }
                let mut user_text = c.to_string();
                if out.is_empty() {
                    if !pending_ctx.is_empty() {
                        let prefix = pending_ctx.join("\n\n");
                        user_text = format!("{prefix}\n\n{user_text}");
                        pending_ctx.clear();
                    }
                    if !tools_hdr.is_empty() && !user_text.contains("Available tools:") {
                        user_text = format!("{user_text}\n\n{tools_hdr}");
                    }
                }
                out.push(Message { role: "user".into(), content: MsgContent::Text(user_text) });
            }
            "assistant" => {
                if let Some(r) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    let rt = r.trim();
                    if !rt.is_empty() {
                        parts.push(Part { kind: "think".into(), text: rt.to_string() });
                    }
                }
                if let Some(c) = content {
                    let ct = c.trim();
                    if !ct.is_empty() {
                        parts.push(Part { kind: "text".into(), text: ct.to_string() });
                    }
                }
                if let Some(tc_val) = m.get("tool_calls") {
                    let is_empty_str = matches!(tc_val, Value::String(s) if s.trim().is_empty());
                    if !tc_val.is_null() && !is_empty_str {
                        let parsed = maybe_parse_json(Some(tc_val))?;
                        let arr = parsed.as_array()?;
                        for call in arr {
                            let co = call.as_object()?;
                            let fn_obj = co.get("function").and_then(|v| v.as_object())?;
                            let name = fn_obj.get("name").and_then(|v| v.as_str())?.trim();
                            if name.is_empty() {
                                return None;
                            }
                            let args_val = maybe_parse_json(fn_obj.get("arguments"))?;
                            if !args_val.is_object() {
                                return None;
                            }
                            let payload = ToolCallPayload { name, arguments: &args_val };
                            parts.push(Part {
                                kind: "tool".into(),
                                text: serde_json::to_string(&payload).ok()?,
                            });
                        }
                    }
                }
            }
            "tool" => {
                if parts.is_empty() {
                    return None;
                }
                let c = content?;
                parts.push(Part { kind: "tool_output".into(), text: c.trim().to_string() });
            }
            _ => return None,
        }
    }
    flush_parts(&mut parts, &mut out);
    if out.len() < 2 || out[0].role != "user" {
        return None;
    }
    for (i, m) in out.iter().enumerate() {
        if m.role != if i % 2 == 0 { "user" } else { "assistant" } {
            return None;
        }
    }
    Some(out)
}

fn convert_row(row: &Value, fmt: Fmt, re: &ConvertersRegex) -> Option<Vec<Message>> {
    let obj = row.as_object()?;
    let raw = match fmt {
        Fmt::Messages => convert_messages(obj),
        Fmt::DpoToSft => convert_dpo_to_sft(obj),
        Fmt::SystemUserAssistant => convert_system_user_assistant(obj),
        Fmt::InstructionAnswer => convert_instruction_answer(obj),
        Fmt::Alpaca => convert_alpaca(obj),
        Fmt::AquilaxReasoning => convert_aquilax_reasoning(obj),
        Fmt::FunctionCalling => convert_function_calling(obj),
        Fmt::ReasoningTrace => convert_reasoning_trace(obj),
        Fmt::ShareGptToolCalls => convert_sharegpt_tool_calls(obj, re),
        Fmt::OpenAiToolCalls => convert_openai_tool_calls(obj),
        Fmt::Auto => convert_sharegpt_tool_calls(obj, re)
            .or_else(|| convert_messages(obj))
            .or_else(|| convert_alpaca(obj))
            .or_else(|| convert_system_user_assistant(obj))
            .or_else(|| convert_instruction_answer(obj)),
    }?;
    sanitize_and_validate(raw, re, true)
}

// =============================================================================
// Universal Arrow -> serde_json::Value Row Decoder (Nested List<Struct>, etc.)
// =============================================================================

static WARNED_ARROW_TYPE: AtomicBool = AtomicBool::new(false);

fn dict_value_at<K: ArrowDictionaryKeyType>(col: &dyn Array, row: usize) -> Option<Value> {
    let dict = col.as_any().downcast_ref::<DictionaryArray<K>>()?;
    let key = dict.key(row)?;
    Some(arrow_value_at(dict.values().as_ref(), key))
}

fn arrow_value_at(col: &dyn Array, row: usize) -> Value {
    if col.is_null(row) {
        return Value::Null;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<BinaryArray>() {
        return Value::String(String::from_utf8_lossy(a.value(row)).into_owned());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        return Value::String(String::from_utf8_lossy(a.value(row)).into_owned());
    }
    if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        return Value::Bool(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int16Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int8Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt16Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt8Array>() {
        return Value::Number(Number::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        return Number::from_f64(a.value(row))
            .map(Value::Number)
            .unwrap_or(Value::Null);
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        return Number::from_f64(a.value(row) as f64)
            .map(Value::Number)
            .unwrap_or(Value::Null);
    }
    if let Some(a) = col.as_any().downcast_ref::<StructArray>() {
        let mut m = Map::with_capacity(a.num_columns());
        for (field, child) in a.fields().iter().zip(a.columns().iter()) {
            m.insert(field.name().clone(), arrow_value_at(child.as_ref(), row));
        }
        return Value::Object(m);
    }
    if let Some(a) = col.as_any().downcast_ref::<ListArray>() {
        let offs = a.value_offsets();
        let start = offs[row] as usize;
        let end = offs[row + 1] as usize;
        let vals = a.values();
        let mut arr = Vec::with_capacity(end.saturating_sub(start));
        for i in start..end {
            arr.push(arrow_value_at(vals.as_ref(), i));
        }
        return Value::Array(arr);
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeListArray>() {
        let offs = a.value_offsets();
        let start = offs[row] as usize;
        let end = offs[row + 1] as usize;
        let vals = a.values();
        let mut arr = Vec::with_capacity(end.saturating_sub(start));
        for i in start..end {
            arr.push(arrow_value_at(vals.as_ref(), i));
        }
        return Value::Array(arr);
    }
    if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
        let sz = a.value_length() as usize;
        let start = row * sz;
        let vals = a.values();
        let mut arr = Vec::with_capacity(sz);
        for i in start..start + sz {
            arr.push(arrow_value_at(vals.as_ref(), i));
        }
        return Value::Array(arr);
    }
    if let Some(a) = col.as_any().downcast_ref::<ListViewArray>() {
        let start = a.offsets()[row] as usize;
        let len = a.sizes()[row] as usize;
        let vals = a.values();
        let mut arr = Vec::with_capacity(len);
        for i in start..start + len {
            arr.push(arrow_value_at(vals.as_ref(), i));
        }
        return Value::Array(arr);
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeListViewArray>() {
        let start = a.offsets()[row] as usize;
        let len = a.sizes()[row] as usize;
        let vals = a.values();
        let mut arr = Vec::with_capacity(len);
        for i in start..start + len {
            arr.push(arrow_value_at(vals.as_ref(), i));
        }
        return Value::Array(arr);
    }
    if let Some(a) = col.as_any().downcast_ref::<MapArray>() {
        let offs = a.value_offsets();
        let start = offs[row] as usize;
        let end = offs[row + 1] as usize;
        let keys = a.keys();
        let vals = a.values();
        let mut m = Map::with_capacity(end.saturating_sub(start));
        for i in start..end {
            let k = match arrow_value_at(keys.as_ref(), i) {
                Value::String(s) => s,
                Value::Null => continue,
                other => other.to_string(),
            };
            m.insert(k, arrow_value_at(vals.as_ref(), i));
        }
        return Value::Object(m);
    }
    if let Some(v) = dict_value_at::<Int8Type>(col, row)
        .or_else(|| dict_value_at::<Int16Type>(col, row))
        .or_else(|| dict_value_at::<Int32Type>(col, row))
        .or_else(|| dict_value_at::<Int64Type>(col, row))
        .or_else(|| dict_value_at::<UInt8Type>(col, row))
        .or_else(|| dict_value_at::<UInt16Type>(col, row))
        .or_else(|| dict_value_at::<UInt32Type>(col, row))
        .or_else(|| dict_value_at::<UInt64Type>(col, row))
    {
        return v;
    }
    if !WARNED_ARROW_TYPE.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[WARN] arrow_value_at: unsupported Arrow DataType {:?}, returning null",
            col.data_type()
        );
    }
    Value::Null
}

// =============================================================================
// HuggingFace Hub Parallel Downloader
// =============================================================================

#[derive(Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
}

fn parse_dotenv_hf_token(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = k.trim();
        if key != "HF_TOKEN" && key != "HUGGING_FACE_HUB_TOKEN" {
            continue;
        }
        let val = v
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if !val.is_empty() && val != "your_hugging_face_token_here" {
            return Some(val);
        }
    }
    None
}

fn load_hf_token(repo_dir: &Path) -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(tok) = std::env::var(var) {
            let t = tok.trim().to_string();
            if !t.is_empty() && t != "your_hugging_face_token_here" {
                return Some(t);
            }
        }
    }
    if let Some(tok) = parse_dotenv_hf_token(&repo_dir.join(".env")) {
        return Some(tok);
    }
    for home_var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = std::env::var(home_var) {
            let p = PathBuf::from(home).join(".cache/huggingface/token");
            if let Ok(tok) = fs::read_to_string(p) {
                let t = tok.trim().to_string();
                if !t.is_empty() && t != "your_hugging_face_token_here" {
                    return Some(t);
                }
            }
        }
    }
    None
}

fn encode_hf_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len() + 16);
    for (idx, seg) in path.split('/').enumerate() {
        if idx > 0 {
            out.push('/');
        }
        for &b in seg.as_bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                out.push(b as char);
            } else {
                use std::fmt::Write as _;
                let _ = write!(out, "%{:02X}", b);
            }
        }
    }
    out
}

fn parse_next_link(header: &str) -> Option<String> {
    for part in header.split(',') {
        if part.contains("rel=\"next\"") {
            let s = part.find('<')? + 1;
            let e = part.find('>')?;
            if e > s {
                return Some(part[s..e].to_string());
            }
        }
    }
    None
}

fn list_hf_tree(
    client: &Client,
    token: Option<&str>,
    repo: &str,
    rev_encoded: &str,
    subpath: &str,
) -> Result<Vec<String>> {
    let clean = encode_hf_path(subpath.trim_matches('/'));
    let mut url = if clean.is_empty() {
        format!("https://huggingface.co/api/datasets/{repo}/tree/{rev_encoded}?recursive=true")
    } else {
        format!("https://huggingface.co/api/datasets/{repo}/tree/{rev_encoded}/{clean}?recursive=true")
    };
    let mut out = Vec::new();
    loop {
        let mut req = client.get(&url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let resp = req.send().with_context(|| format!("HF tree GET {url}"))?;
        if !resp.status().is_success() {
            return Err(anyhow!("HTTP {} listing {repo}@{rev_encoded}/{clean}", resp.status()));
        }
        let next = resp
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_next_link);
        let entries: Vec<HfTreeEntry> = serde_json::from_reader(resp)?;
        for e in entries {
            if e.entry_type == "file" {
                out.push(e.path);
            }
        }
        match next {
            Some(n) => url = n,
            None => break,
        }
    }
    Ok(out)
}

fn path_split_tokens(path: &str) -> (Vec<String>, Vec<String>) {
    let low = path.to_ascii_lowercase();
    let mut segs: Vec<&str> = low.split('/').filter(|s| !s.is_empty()).collect();
    let file = segs.pop().unwrap_or("");
    let dirs: Vec<String> = segs.into_iter().map(|s| s.to_string()).collect();
    let file_tokens: Vec<String> = file
        .split(|c: char| matches!(c, '_' | '-' | '.'))
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    (dirs, file_tokens)
}

fn has_non_train_split_token(dirs: &[String], file_tokens: &[String]) -> bool {
    const NON_TRAIN: &[&str] = &["test", "tests", "val", "valid", "validation", "dev", "eval"];
    dirs.iter().any(|d| NON_TRAIN.contains(&d.as_str()))
        || file_tokens.iter().any(|t| NON_TRAIN.contains(&t.as_str()))
}

fn matches_split_name(dirs: &[String], file_tokens: &[String], split_low: &str) -> bool {
    if dirs.iter().any(|d| d == split_low) {
        return true;
    }
    let split_toks: Vec<&str> = split_low
        .split(|c: char| matches!(c, '_' | '-'))
        .filter(|s| !s.is_empty())
        .collect();
    if split_toks.is_empty() || file_tokens.len() < split_toks.len() {
        return false;
    }
    file_tokens
        .windows(split_toks.len())
        .any(|w| w.iter().zip(split_toks.iter()).all(|(a, b)| a == b))
}

fn filter_data_files(files: &[String], split: &str) -> Vec<String> {
    let is_data = |p: &str| {
        let low = p.to_ascii_lowercase();
        low.ends_with(".parquet")
            || low.ends_with(".jsonl")
            || low.ends_with(".jsonl.gz")
            || low.ends_with(".json")
            || low.ends_with(".json.gz")
    };
    let mut cands: Vec<String> = files.iter().filter(|p| is_data(p)).cloned().collect();
    cands.sort();
    // Prefer parquet if present
    let parquets: Vec<String> = cands
        .iter()
        .filter(|p| p.to_ascii_lowercase().ends_with(".parquet"))
        .cloned()
        .collect();
    if !parquets.is_empty() {
        cands = parquets;
    }
    let split_low = split.to_ascii_lowercase();
    let split_matched: Vec<String> = cands
        .iter()
        .filter(|p| {
            let (dirs, ftoks) = path_split_tokens(p);
            matches_split_name(&dirs, &ftoks, &split_low)
                && (split_low != "train" || !has_non_train_split_token(&dirs, &ftoks))
        })
        .cloned()
        .collect();
    if !split_matched.is_empty() {
        return split_matched;
    }
    // For non-"train" splits (e.g. train_sft, tool_calling, knowledge_agent), never fall back across splits.
    if split_low != "train" {
        return Vec::new();
    }
    let no_test: Vec<String> = cands
        .iter()
        .filter(|p| {
            let (dirs, ftoks) = path_split_tokens(p);
            !has_non_train_split_token(&dirs, &ftoks)
        })
        .cloned()
        .collect();
    if !no_test.is_empty() { no_test } else { cands }
}

fn resolve_source_urls(client: &Client, token: Option<&str>, spec: &SourceSpec) -> Result<Vec<(String, String)>> {
    // 1. Explicit pinned data_files on main
    if !spec.data_files.is_empty() {
        return Ok(spec
            .data_files
            .iter()
            .map(|p| {
                (
                    (*p).to_string(),
                    format!(
                        "https://huggingface.co/datasets/{}/resolve/main/{}",
                        spec.hf_name,
                        encode_hf_path(p)
                    ),
                )
            })
            .collect());
    }

    // 2. Explicit refs/convert/parquet or subset -> query HF auto-converted parquet branch first
    if spec.revision == Some("refs/convert/parquet") || spec.hf_subset.is_some() {
        let sub = match spec.hf_subset {
            Some(s) => format!("{s}/{}", spec.split),
            None => String::new(),
        };
        if let Ok(files) = list_hf_tree(client, token, spec.hf_name, "refs%2Fconvert%2Fparquet", &sub) {
            let picked = filter_data_files(&files, spec.split);
            if !picked.is_empty() {
                return Ok(picked
                    .into_iter()
                    .map(|p| {
                        let url = format!(
                            "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}",
                            spec.hf_name,
                            encode_hf_path(&p)
                        );
                        (p, url)
                    })
                    .collect());
            }
        }
        // If a specific subset was requested, try main/<subset> before failing — never silently mix all subsets.
        if let Some(subset) = spec.hf_subset {
            if let Ok(files) = list_hf_tree(client, token, spec.hf_name, "main", subset) {
                let picked = filter_data_files(&files, spec.split);
                if !picked.is_empty() {
                    return Ok(picked
                        .into_iter()
                        .map(|p| {
                            let url = format!(
                                "https://huggingface.co/datasets/{}/resolve/main/{}",
                                spec.hf_name,
                                encode_hf_path(&p)
                            );
                            (p, url)
                        })
                        .collect());
                }
            }
            return Err(anyhow!(
                "No data files found for subset '{subset}' split '{}' in {}",
                spec.split,
                spec.hf_name
            ));
        }
    }

    // 3. Query tree/main
    if let Ok(files) = list_hf_tree(client, token, spec.hf_name, "main", "") {
        let picked = filter_data_files(&files, spec.split);
        if !picked.is_empty() {
            return Ok(picked
                .into_iter()
                .map(|p| {
                    let url = format!(
                        "https://huggingface.co/datasets/{}/resolve/main/{}",
                        spec.hf_name,
                        encode_hf_path(&p)
                    );
                    (p, url)
                })
                .collect());
        }
    }

    // 4. Fallback: HF auto-converted parquet branch (covers CSV/script-only repos)
    let files = list_hf_tree(client, token, spec.hf_name, "refs%2Fconvert%2Fparquet", "")?;
    let picked = filter_data_files(&files, spec.split);
    if picked.is_empty() {
        return Err(anyhow!(
            "No supported data files found for {} split '{}'",
            spec.hf_name,
            spec.split
        ));
    }
    Ok(picked
        .into_iter()
        .map(|p| {
            let url = format!(
                "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}",
                spec.hf_name,
                encode_hf_path(&p)
            );
            (p, url)
        })
        .collect())
}

const MAX_INMEM_DOWNLOAD_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB cap to prevent OOM SIGKILL

fn download_bytes(client: &Client, token: Option<&str>, url: &str) -> Result<Bytes> {
    let mut last_err = None;
    for attempt in 0..6u32 {
        let mut req = client.get(url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let mut retry_after_secs: Option<u64> = None;
        match req.send() {
            Ok(resp) if resp.status().is_success() => {
                let expected_len = resp
                    .headers()
                    .get(reqwest::header::CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                let is_encoded = resp.headers().contains_key(reqwest::header::CONTENT_ENCODING);
                if let Some(exp) = expected_len {
                    if exp > MAX_INMEM_DOWNLOAD_BYTES {
                        return Err(anyhow!(
                            "Refusing in-memory download for {url}: {exp} bytes exceeds {} MiB limit (use sharded parquet or streaming jsonl)",
                            MAX_INMEM_DOWNLOAD_BYTES / (1024 * 1024)
                        ));
                    }
                }
                let mut buf = Vec::with_capacity(
                    expected_len.unwrap_or(0).min(64 * 1024 * 1024) as usize,
                );
                let mut limited = resp.take(MAX_INMEM_DOWNLOAD_BYTES + 1);
                match limited.read_to_end(&mut buf) {
                    Ok(_) => {
                        if (buf.len() as u64) > MAX_INMEM_DOWNLOAD_BYTES {
                            return Err(anyhow!(
                                "Refusing in-memory download for {url}: stream exceeded {} MiB limit",
                                MAX_INMEM_DOWNLOAD_BYTES / (1024 * 1024)
                            ));
                        }
                        if let Some(exp) = expected_len {
                            if !is_encoded && buf.len() as u64 != exp {
                                last_err = Some(anyhow!(
                                    "Truncated download for {url}: got {} bytes, expected {exp}",
                                    buf.len()
                                ));
                            } else {
                                return Ok(Bytes::from(buf));
                            }
                        } else {
                            return Ok(Bytes::from(buf));
                        }
                    }
                    Err(e) => last_err = Some(anyhow!("{e}")),
                }
            }
            Ok(resp) => {
                let st = resp.status();
                if matches!(st.as_u16(), 429 | 503) {
                    retry_after_secs = resp
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .map(|s| s.clamp(1, 60));
                }
                last_err = Some(anyhow!("HTTP {st} for {url}"));
                if matches!(st.as_u16(), 401 | 403 | 404) {
                    break;
                }
            }
            Err(e) => last_err = Some(anyhow!("{e}")),
        }
        let jitter_ms = (hash_str(url) ^ (attempt as u64 * 0x9E37_79B9)) % 400;
        let delay = match retry_after_secs {
            Some(secs) => Duration::from_secs(secs) + Duration::from_millis(jitter_ms),
            None => Duration::from_millis(500u64.saturating_mul(1u64 << attempt.min(5)) + jitter_ms),
        };
        std::thread::sleep(delay);
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Download failed: {url}")))
}

fn ingest_jsonl_reader<R: Read>(
    reader: R,
    spec: &SourceSpec,
    re: &ConvertersRegex,
    seen: &mut FxHashSet<u64>,
    count: &mut usize,
    writer: &mut BufWriter<File>,
) -> Result<()> {
    let br = BufReader::with_capacity(256 * 1024, reader);
    for line_res in br.lines() {
        if *count >= spec.max_rows {
            break;
        }
        let line = match line_res {
            Ok(l) => l,
            Err(_) => continue,
        };
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(s) {
            if !ingest_value_row(&val, spec, re, seen, count, writer)? {
                break;
            }
        }
    }
    Ok(())
}

fn stream_jsonl_url(
    client: &Client,
    token: Option<&str>,
    url: &str,
    is_gz: bool,
    spec: &SourceSpec,
    re: &ConvertersRegex,
    seen: &mut FxHashSet<u64>,
    count: &mut usize,
    writer: &mut BufWriter<File>,
) -> Result<()> {
    let mut last_err = None;
    for attempt in 0..6u32 {
        let mut req = client.get(url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let mut retry_after_secs: Option<u64> = None;
        match req.send() {
            Ok(resp) if resp.status().is_success() => {
                return if is_gz {
                    ingest_jsonl_reader(MultiGzDecoder::new(resp), spec, re, seen, count, writer)
                } else {
                    ingest_jsonl_reader(resp, spec, re, seen, count, writer)
                };
            }
            Ok(resp) => {
                let st = resp.status();
                if matches!(st.as_u16(), 429 | 503) {
                    retry_after_secs = resp
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .map(|s| s.clamp(1, 60));
                }
                last_err = Some(anyhow!("HTTP {st} for {url}"));
                if matches!(st.as_u16(), 401 | 403 | 404) {
                    break;
                }
            }
            Err(e) => last_err = Some(anyhow!("{e}")),
        }
        let jitter_ms = (hash_str(url) ^ (attempt as u64 * 0x9E37_79B9)) % 400;
        let delay = match retry_after_secs {
            Some(secs) => Duration::from_secs(secs) + Duration::from_millis(jitter_ms),
            None => Duration::from_millis(500u64.saturating_mul(1u64 << attempt.min(5)) + jitter_ms),
        };
        std::thread::sleep(delay);
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Streaming download failed: {url}")))
}

#[inline]
fn hash_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    s.hash(&mut h);
    h.finish()
}

fn ingest_value_row(
    val: &Value,
    spec: &SourceSpec,
    re: &ConvertersRegex,
    seen: &mut FxHashSet<u64>,
    count: &mut usize,
    writer: &mut BufWriter<File>,
) -> Result<bool> {
    if *count >= spec.max_rows {
        return Ok(false);
    }
    let Some(msgs) = convert_row(val, spec.fmt, re) else {
        return Ok(true);
    };
    let Ok(line) = serde_json::to_string(&msgs) else {
        return Ok(true);
    };
    let h = hash_str(&line);
    if !seen.insert(h) {
        return Ok(true);
    }
    writeln!(writer, "{line}")?;
    *count += 1;
    Ok(*count < spec.max_rows)
}

fn process_downloaded_file(
    path: &str,
    data: Bytes,
    spec: &SourceSpec,
    re: &ConvertersRegex,
    seen: &mut FxHashSet<u64>,
    count: &mut usize,
    writer: &mut BufWriter<File>,
) -> Result<()> {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".parquet") {
        let builder = ParquetRecordBatchReaderBuilder::try_new(data)?;
        let reader = builder.with_batch_size(2048).build()?;
        for batch_res in reader {
            if *count >= spec.max_rows {
                break;
            }
            let batch = batch_res?;
            let schema = batch.schema();
            let ncols = batch.num_columns();
            for row_i in 0..batch.num_rows() {
                let mut map = Map::with_capacity(ncols);
                for ci in 0..ncols {
                    map.insert(
                        schema.field(ci).name().clone(),
                        arrow_value_at(batch.column(ci).as_ref(), row_i),
                    );
                }
                if !ingest_value_row(&Value::Object(map), spec, re, seen, count, writer)? {
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    // Handle .jsonl, .json, .jsonl.gz, .json.gz (zero extra Vec copy when uncompressed)
    let decompressed: Vec<u8>;
    let raw_bytes: &[u8] = if low.ends_with(".gz") {
        let mut gz = MultiGzDecoder::new(&data[..]);
        let mut dec = Vec::new();
        gz.read_to_end(&mut dec)?;
        decompressed = dec;
        &decompressed
    } else {
        &data[..]
    };

    let first_non_ws = raw_bytes
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace());

    if first_non_ws == Some(b'[') {
        let arr: Vec<Value> = serde_json::from_slice(raw_bytes)?;
        for val in &arr {
            if !ingest_value_row(val, spec, re, seen, count, writer)? {
                break;
            }
        }
    } else {
        let br = BufReader::new(raw_bytes);
        for line_res in br.lines() {
            if *count >= spec.max_rows {
                break;
            }
            let line = match line_res {
                Ok(l) => l,
                Err(_) => continue,
            };
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(s) {
                if !ingest_value_row(&val, spec, re, seen, count, writer)? {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn load_jsonl_conversations(
    path: &Path,
    re: &ConvertersRegex,
    apply_char_cap: bool,
    require_clean_ending: bool,
    filter_agentic_contamination: bool,
    max_rows: Option<usize>,
) -> Result<Vec<Vec<Message>>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let br = BufReader::with_capacity(512 * 1024, f);
    let cap = max_rows.unwrap_or(usize::MAX);
    let mut out = Vec::new();
    for line_res in br.lines() {
        if out.len() >= cap {
            break;
        }
        let Ok(line) = line_res else { continue };
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(msgs) = serde_json::from_str::<Vec<Message>>(s) {
            if filter_agentic_contamination && has_agentic_transcript_contamination(&msgs) {
                continue;
            }
            if let Some(valid) = sanitize_and_validate(msgs, re, apply_char_cap) {
                if require_clean_ending && !has_clean_ending(&valid) {
                    continue;
                }
                out.push(valid);
            }
        }
    }
    Ok(out)
}

fn has_valid_cached_jsonl(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else { return false };
    if !meta.is_file() || meta.len() == 0 {
        return false;
    }
    let Ok(f) = File::open(path) else { return false };
    let br = BufReader::new(f);
    for line_res in br.lines().take(16) {
        let Ok(line) = line_res else { continue };
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if serde_json::from_str::<Vec<Message>>(s).is_ok() {
            return true;
        }
    }
    false
}

fn count_valid_jsonl_lines(path: &Path) -> usize {
    let Ok(meta) = fs::metadata(path) else { return 0 };
    if !meta.is_file() || meta.len() == 0 {
        return 0;
    }
    let Ok(f) = File::open(path) else { return 0 };
    let br = BufReader::with_capacity(256 * 1024, f);
    let mut n = 0usize;
    let mut verified_schema = false;
    for line_res in br.lines() {
        let Ok(line) = line_res else { continue };
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if !verified_schema {
            if serde_json::from_str::<Vec<Message>>(s).is_err() {
                return 0;
            }
            verified_schema = true;
        }
        n += 1;
    }
    if verified_schema { n } else { 0 }
}

fn fetch_or_load_external_source(
    client: &Client,
    token: Option<&str>,
    spec: &SourceSpec,
    _repo_sft_dir: &Path,
    cache_dir: &Path,
    prev_v5_cache_dir: &Path,
    tmp_dir: &Path,
    re: &ConvertersRegex,
) -> Option<(String, usize, usize, PathBuf)> {
    let t0 = Instant::now();
    // 1. Check versioned v6 cache_dir first (never reuse stale unversioned cache or legacy repo files)
    let cand = cache_dir.join(spec.output_file);
    if has_valid_cached_jsonl(&cand) {
        println!(
            "  [CACHE] {:28} ready ({:.1}s) <- {}",
            spec.name,
            t0.elapsed().as_secs_f64(),
            cand.display()
        );
        return Some((spec.name.to_string(), spec.epochs, spec.max_rows, cand));
    }

    // 1b. Smart migration from clean v5 cache only if v5 already has >= spec.max_rows
    //     (or completely exhausted small upstream splits primus_instruct / primus_reasoning < 1,900 rows)
    let v5_cand = prev_v5_cache_dir.join(spec.output_file);
    let v5_lines = count_valid_jsonl_lines(&v5_cand);
    let can_reuse_v5 = v5_lines >= spec.max_rows
        || ((spec.name == "primus_instruct" || spec.name == "primus_reasoning")
            && v5_lines > 0
            && v5_lines < 1_900);
    if can_reuse_v5 {
        let tmp_dst = cache_dir.join(format!("{}.tmp", spec.output_file));
        if fs::copy(&v5_cand, &tmp_dst).is_ok() {
            if fs::rename(&tmp_dst, &cand).is_err() {
                let _ = fs::copy(&tmp_dst, &cand);
                let _ = fs::remove_file(&tmp_dst);
            }
            println!(
                "  [CACHE] {:28} migrated {} rows from v5 ({:.1}s) -> {}",
                spec.name,
                v5_lines,
                t0.elapsed().as_secs_f64(),
                cand.display()
            );
            return Some((spec.name.to_string(), spec.epochs, spec.max_rows, cand));
        }
    }

    if spec.gated && token.is_none() {
        println!("  [SKIP]  {:28} gated dataset requires HF_TOKEN", spec.name);
        return None;
    }

    let urls = match resolve_source_urls(client, token, spec) {
        Ok(u) => u,
        Err(e) => {
            println!("  [WARN]  {:28} list failed: {e}", spec.name);
            return None;
        }
    };

    // Write to fast local SSD tmp_dir first so Drive FUSE never sees partial writes
    let local_tmp = tmp_dir.join(format!("{}.jsonl", spec.name));
    let Ok(f) = File::create(&local_tmp) else {
        println!("  [WARN]  {:28} cannot create tmp file {}", spec.name, local_tmp.display());
        return None;
    };
    let mut writer = BufWriter::with_capacity(512 * 1024, f);
    let mut seen = FxHashSet::default();
    let mut count = 0usize;
    let mut had_error = false;

    for (rpath, url) in &urls {
        if count >= spec.max_rows {
            break;
        }
        let low = rpath.to_ascii_lowercase();
        if low.ends_with(".jsonl") || low.ends_with(".jsonl.gz") {
            let is_gz = low.ends_with(".gz");
            if let Err(e) =
                stream_jsonl_url(client, token, url, is_gz, spec, re, &mut seen, &mut count, &mut writer)
            {
                had_error = true;
                println!("  [WARN]  {:28} stream failed on {rpath}: {e}", spec.name);
                if e.to_string().contains("HTTP 401") || e.to_string().contains("HTTP 403") {
                    break;
                }
            }
            continue;
        }
        match download_bytes(client, token, url) {
            Ok(data) => {
                if let Err(e) =
                    process_downloaded_file(rpath, data, spec, re, &mut seen, &mut count, &mut writer)
                {
                    had_error = true;
                    println!("  [WARN]  {:28} parse error on {rpath}: {e}", spec.name);
                }
            }
            Err(e) => {
                had_error = true;
                println!("  [WARN]  {:28} download failed on {rpath}: {e}", spec.name);
                if e.to_string().contains("HTTP 401") || e.to_string().contains("HTTP 403") {
                    break;
                }
            }
        }
    }

    if let Err(e) = writer.flush() {
        had_error = true;
        println!("  [WARN]  {:28} flush failed: {e}", spec.name);
    }
    drop(writer);

    if count == 0 {
        let _ = fs::remove_file(&local_tmp);
        println!("  [EMPTY] {:28} 0 convs ({:.1}s)", spec.name, t0.elapsed().as_secs_f64());
        return None;
    }

    // Only publish to persistent cache_dir if complete (zero errors or reached max_rows)
    if !had_error || count >= spec.max_rows {
        let cache_dst = cache_dir.join(spec.output_file);
        let cache_tmp = cache_dir.join(format!("{}.tmp", spec.output_file));
        if fs::copy(&local_tmp, &cache_tmp).is_ok() {
            if fs::rename(&cache_tmp, &cache_dst).is_err() {
                let _ = fs::copy(&cache_tmp, &cache_dst);
                let _ = fs::remove_file(&cache_tmp);
            }
        }
        println!(
            "  [DONE]  {:28} {:7} convs ({:.1}s, {} files)",
            spec.name,
            count,
            t0.elapsed().as_secs_f64(),
            urls.len()
        );
    } else {
        println!(
            "  [PART]  {:28} {:7} convs ({:.1}s) — partial due to errors; skipped Drive cache",
            spec.name,
            count,
            t0.elapsed().as_secs_f64()
        );
    }
    // Phase 2 reads directly from fast local SSD tmp file
    Some((spec.name.to_string(), spec.epochs, spec.max_rows, local_tmp))
}

// =============================================================================
// NCTK Tokenizer Loader & Exact `render_conversation`
// =============================================================================

struct SftTokenizer {
    bpe: CoreBPE,
    vocab_size: u32,
    bos: u32,
    user_start: u32,
    user_end: u32,
    assistant_start: u32,
    assistant_end: u32,
    think_start: Option<u32>,
    think_end: Option<u32>,
    tool_start: Option<u32>,
    tool_end: Option<u32>,
    output_start: Option<u32>,
    output_end: Option<u32>,
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > data.len() {
        return Err(anyhow!("Unexpected EOF in NCTK blob at {}", *pos));
    }
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn load_nctk_tokenizer(path: &Path) -> Result<SftTokenizer> {
    let bytes = fs::read(path).with_context(|| format!("read NCTK blob {}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != NCTK_MAGIC {
        return Err(anyhow!("Invalid NCTK magic in {}", path.display()));
    }
    let mut pos = 4usize;
    let bos = read_u32_le(&bytes, &mut pos)?;
    let pat_len = read_u32_le(&bytes, &mut pos)? as usize;
    let pattern = std::str::from_utf8(&bytes[pos..pos + pat_len])?.to_string();
    pos += pat_len;

    let num_ranks = read_u32_le(&bytes, &mut pos)? as usize;
    let mut encoder: FxHashMap<Vec<u8>, Rank> =
        FxHashMap::with_capacity_and_hasher(num_ranks, Default::default());
    let mut max_id = bos;
    for _ in 0..num_ranks {
        let klen = read_u32_le(&bytes, &mut pos)? as usize;
        let key = bytes[pos..pos + klen].to_vec();
        pos += klen;
        let rank = read_u32_le(&bytes, &mut pos)?;
        if rank > max_id {
            max_id = rank;
        }
        encoder.insert(key, rank);
    }

    let num_special = read_u32_le(&bytes, &mut pos)? as usize;
    let mut specials: FxHashMap<String, Rank> =
        FxHashMap::with_capacity_and_hasher(num_special, Default::default());
    for _ in 0..num_special {
        let klen = read_u32_le(&bytes, &mut pos)? as usize;
        let key = std::str::from_utf8(&bytes[pos..pos + klen])?.to_string();
        pos += klen;
        let rank = read_u32_le(&bytes, &mut pos)?;
        if rank > max_id {
            max_id = rank;
        }
        specials.insert(key, rank);
    }

    let get_req = |k: &str| -> Result<u32> {
        specials
            .get(k)
            .copied()
            .ok_or_else(|| anyhow!("Missing required special token {k} in NCTK blob"))
    };
    let user_start = get_req("<|user_start|>")?;
    let user_end = get_req("<|user_end|>")?;
    let assistant_start = get_req("<|assistant_start|>")?;
    let assistant_end = get_req("<|assistant_end|>")?;
    let think_start = specials.get("<|think_start|>").copied();
    let think_end = specials.get("<|think_end|>").copied();
    let tool_start = specials.get("<|tool_start|>").copied();
    let tool_end = specials.get("<|tool_end|>").copied();
    let output_start = specials.get("<|output_start|>").copied();
    let output_end = specials.get("<|output_end|>").copied();

    let bpe = CoreBPE::new(encoder, specials, &pattern)
        .map_err(|e| anyhow!("CoreBPE::new failed: {e}"))?;

    Ok(SftTokenizer {
        bpe,
        vocab_size: max_id + 1,
        bos,
        user_start,
        user_end,
        assistant_start,
        assistant_end,
        think_start,
        think_end,
        tool_start,
        tool_end,
        output_start,
        output_end,
    })
}

impl SftTokenizer {
    /// Renders a conversation identically to `RustBPETokenizer.render_conversation`
    /// (`mesosfer/data/tokenizer.py:295-410`) and packs `mask == 0` into `SFT_UNSUP_BIT`.
    fn render_conversation_packed(&self, msgs: &[Message], max_seq_len: usize) -> Option<Vec<u32>> {
        if msgs.is_empty() {
            return None;
        }
        let row_capacity = max_seq_len + 1;
        let mut owned_msgs: Vec<Message>;
        let body: &[Message] = if msgs[0].role == "system" {
            if msgs.len() < 3 || msgs[1].role != "user" {
                return None;
            }
            let sys_txt = match &msgs[0].content {
                MsgContent::Text(s) => s.as_str(),
                _ => return None,
            };
            let usr_txt = match &msgs[1].content {
                MsgContent::Text(s) => s.as_str(),
                _ => return None,
            };
            owned_msgs = msgs[1..].to_vec();
            owned_msgs[0].content = MsgContent::Text(format!("{sys_txt}\n\n{usr_txt}"));
            &owned_msgs
        } else {
            msgs
        };

        let mut packed: Vec<u32> = Vec::with_capacity(512);
        let mut sup_count = 0usize;
        let push_tok = |buf: &mut Vec<u32>, sup: &mut usize, id: u32, masked_in: bool| {
            if masked_in {
                buf.push(id);
                *sup += 1;
            } else {
                buf.push(id | SFT_UNSUP_BIT);
            }
        };
        let push_slice = |buf: &mut Vec<u32>, sup: &mut usize, ids: &[u32], masked_in: bool| {
            if masked_in {
                buf.extend_from_slice(ids);
                *sup += ids.len();
            } else {
                buf.extend(ids.iter().map(|&id| id | SFT_UNSUP_BIT));
            }
        };

        push_tok(&mut packed, &mut sup_count, self.bos, false);
        for (i, m) in body.iter().enumerate() {
            let expected = if i % 2 == 0 { "user" } else { "assistant" };
            if m.role != expected {
                return None;
            }
            if expected == "user" {
                let MsgContent::Text(ref txt) = m.content else {
                    return None;
                };
                let ids = self.bpe.encode_ordinary(txt);
                push_tok(&mut packed, &mut sup_count, self.user_start, false);
                push_slice(&mut packed, &mut sup_count, &ids, false);
                push_tok(&mut packed, &mut sup_count, self.user_end, false);
            } else {
                push_tok(&mut packed, &mut sup_count, self.assistant_start, false);
                match &m.content {
                    MsgContent::Text(txt) => {
                        let ids = self.bpe.encode_ordinary(txt);
                        push_slice(&mut packed, &mut sup_count, &ids, true);
                    }
                    MsgContent::Parts(parts) => {
                        for p in parts {
                            let ids = self.bpe.encode_ordinary(&p.text);
                            match p.kind.as_str() {
                                "text" => push_slice(&mut packed, &mut sup_count, &ids, true),
                                "think" => {
                                    if let (Some(ts), Some(te)) = (self.think_start, self.think_end) {
                                        push_tok(&mut packed, &mut sup_count, ts, true);
                                        push_slice(&mut packed, &mut sup_count, &ids, true);
                                        push_tok(&mut packed, &mut sup_count, te, true);
                                    } else {
                                        let ts = self.bpe.encode_ordinary("<think>\n");
                                        let te = self.bpe.encode_ordinary("\n</think>\n");
                                        push_slice(&mut packed, &mut sup_count, &ts, true);
                                        push_slice(&mut packed, &mut sup_count, &ids, true);
                                        push_slice(&mut packed, &mut sup_count, &te, true);
                                    }
                                }
                                "tool" => {
                                    if let (Some(ts), Some(te)) = (self.tool_start, self.tool_end) {
                                        push_tok(&mut packed, &mut sup_count, ts, true);
                                        push_slice(&mut packed, &mut sup_count, &ids, true);
                                        push_tok(&mut packed, &mut sup_count, te, true);
                                    } else {
                                        let ts = self.bpe.encode_ordinary("<tool_call>");
                                        let te = self.bpe.encode_ordinary("</tool_call>");
                                        push_slice(&mut packed, &mut sup_count, &ts, true);
                                        push_slice(&mut packed, &mut sup_count, &ids, true);
                                        push_slice(&mut packed, &mut sup_count, &te, true);
                                    }
                                }
                                "tool_output" => {
                                    if let (Some(os), Some(oe)) = (self.output_start, self.output_end) {
                                        push_tok(&mut packed, &mut sup_count, os, false);
                                        push_slice(&mut packed, &mut sup_count, &ids, false);
                                        push_tok(&mut packed, &mut sup_count, oe, false);
                                    } else {
                                        let os = self.bpe.encode_ordinary("<tool_response>");
                                        let oe = self.bpe.encode_ordinary("</tool_response>");
                                        push_slice(&mut packed, &mut sup_count, &os, false);
                                        push_slice(&mut packed, &mut sup_count, &ids, false);
                                        push_slice(&mut packed, &mut sup_count, &oe, false);
                                    }
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                push_tok(&mut packed, &mut sup_count, self.assistant_end, true);
            }
            if packed.len() > row_capacity {
                return None;
            }
        }

        // Exact chat_sft.py:448-455 validation filter
        let n = packed.len();
        if n < 6 || n > row_capacity || sup_count < 2 {
            return None;
        }
        if (packed[0] & !SFT_UNSUP_BIT) != self.bos || (packed[0] & SFT_UNSUP_BIT) == 0 {
            return None;
        }
        if packed[n - 1] != self.assistant_end || (packed[n - 2] & SFT_UNSUP_BIT) != 0 {
            return None;
        }
        Some(packed)
    }
}

// =============================================================================
// Pattern C Binary Shard Writer (dtype_bytes = 4) & Low-RAM Flat Token Arena
// =============================================================================

struct TokenArena {
    tokens: Vec<u32>,
    docs: Vec<(usize, usize)>, // (start, len)
    sup_tokens: Vec<u32>,
}

impl TokenArena {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            docs: Vec::new(),
            sup_tokens: Vec::new(),
        }
    }

    fn push(&mut self, doc: &[u32]) -> usize {
        let start = self.tokens.len();
        self.tokens.extend_from_slice(doc);
        let sup = doc.iter().filter(|&&t| (t & SFT_UNSUP_BIT) == 0).count() as u32;
        let id = self.docs.len();
        self.docs.push((start, doc.len()));
        self.sup_tokens.push(sup);
        id
    }

    #[inline]
    fn slice(&self, id: usize) -> &[u32] {
        let (start, len) = self.docs[id];
        &self.tokens[start..start + len]
    }
}

fn write_pretok_shard_from_arena(
    out_dir: &Path,
    stem: &str,
    arena: &TokenArena,
    doc_ids: &[usize],
    bos_token_id: u32,
    vocab_size: u32,
) -> Result<(u64, u64, u64)> {
    let bin_path = out_dir.join(format!("{stem}.tok.bin"));
    let idx_path = out_dir.join(format!("{stem}.tok.idx"));

    let mut bin_writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&bin_path)?);
    bin_writer.write_all(&[0u8; HEADER_LEN])?;

    let mut offsets: Vec<u64> = Vec::with_capacity(doc_ids.len() + 1);
    offsets.push(0);
    let mut total_tokens = 0u64;
    let mut total_sup = 0u64;
    for &id in doc_ids {
        let doc = arena.slice(id);
        for &tok in doc {
            bin_writer.write_all(&tok.to_le_bytes())?;
        }
        total_tokens += doc.len() as u64;
        total_sup += arena.sup_tokens[id] as u64;
        offsets.push(total_tokens);
    }
    bin_writer.flush()?;
    let mut raw_bin = bin_writer.into_inner()?;
    raw_bin.seek(SeekFrom::Start(0))?;

    let mut bin_hdr = [0u8; HEADER_LEN];
    bin_hdr[0..8].copy_from_slice(TOK_BIN_MAGIC);
    bin_hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    bin_hdr[12..16].copy_from_slice(&4u32.to_le_bytes()); // Always u32 for SFT_UNSUP_BIT
    bin_hdr[16..20].copy_from_slice(&bos_token_id.to_le_bytes());
    bin_hdr[20..24].copy_from_slice(&vocab_size.to_le_bytes());
    bin_hdr[24..32].copy_from_slice(&total_tokens.to_le_bytes());
    raw_bin.write_all(&bin_hdr)?;
    raw_bin.flush()?;

    let mut idx_writer = BufWriter::with_capacity(1024 * 1024, File::create(&idx_path)?);
    let mut idx_hdr = [0u8; HEADER_LEN];
    idx_hdr[0..8].copy_from_slice(TOK_IDX_MAGIC);
    idx_hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    idx_hdr[12..16].copy_from_slice(&1u32.to_le_bytes());
    idx_hdr[16..24].copy_from_slice(&(doc_ids.len() as u64).to_le_bytes());
    idx_hdr[24..32].copy_from_slice(&total_tokens.to_le_bytes());
    idx_writer.write_all(&idx_hdr)?;
    for off in &offsets {
        idx_writer.write_all(&off.to_le_bytes())?;
    }
    idx_writer.flush()?;

    Ok((doc_ids.len() as u64, total_tokens, total_sup))
}

// =============================================================================
// Main Entrypoint
// =============================================================================

fn main() -> Result<()> {
    let args = Args::parse();
    let t_start = Instant::now();
    fs::create_dir_all(&args.cache_dir)?;
    fs::create_dir_all(&args.output_dir)?;
    let tmp_dl_dir = args.output_dir.join("_tmp_dl");
    fs::create_dir_all(&tmp_dl_dir)?;

    let token = load_hf_token(&args.repo_dir);
    println!(
        "[FAST_SFT] Starting parallel SFT prep | workers={} | max_seq_len={} | hf_token={}",
        args.workers,
        args.max_seq_len,
        if token.is_some() { "present" } else { "none (gated skipped)" }
    );

    let tok = Arc::new(load_nctk_tokenizer(&args.tok_blob)?);
    println!(
        "[FAST_SFT] Loaded NCTK tokenizer: vocab={} bos={} asst_end={}",
        tok.vocab_size, tok.bos, tok.assistant_end
    );

    let reg: HashMap<&str, SourceSpec> = source_registry()
        .into_iter()
        .map(|s| (s.name, s))
        .collect();
    let mut selected_specs: Vec<SourceSpec> = Vec::new();
    for raw in args.sources.split(|c: char| c == ',' || c.is_whitespace()) {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let spec = reg
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("Unknown SFT source: '{name}'"))?;
        selected_specs.push(spec);
    }

    let client = Client::builder()
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(8)
        .user_agent("mesosfer-fast-sft-prepare/0.2")
        .build()?;

    let re = Arc::new(ConvertersRegex::new());
    let repo_sft_dir = args.repo_dir.join("data").join("sft");

    let v5_cache_dir = args.cache_dir.join("v5");
    let v6_cache_dir = args.cache_dir.join("v6");
    fs::create_dir_all(&v6_cache_dir)?;

    // Phase 1: Parallel download/cache of external HF sources (returns file paths only; low RAM!)
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers.max(1))
        .build()?;
    let done_counter = AtomicUsize::new(0);
    let total_ext = selected_specs.len();
    let external_paths: Vec<(String, usize, usize, PathBuf)> = pool.install(|| {
        selected_specs
            .par_iter()
            .filter_map(|spec| {
                let res = fetch_or_load_external_source(
                    &client,
                    token.as_deref(),
                    spec,
                    &repo_sft_dir,
                    &v6_cache_dir,
                    &v5_cache_dir,
                    &tmp_dl_dir,
                    &re,
                );
                let d = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
                println!("[FAST_SFT] External progress: {d}/{total_ext} sources completed");
                res
            })
            .collect()
    });

    // Build Phase 2 source list:
    // (name, epochs, path, apply_char_cap, require_clean_ending, filter_agentic, max_rows)
    // Clean SFT v6: zero-clone mesosfer_cyber_core_v5 (198 rows x2) + balanced natural-prose volume
    // so 2 outer epochs reach full trunk convergence (~900-1050 steps) without template regurgitation.
    let mut local_specs: Vec<(&str, usize, bool, bool, Option<usize>)> = vec![
        ("identity_conversations.jsonl", 3, true, false, None),
        ("identity_conversations_en.jsonl", 3, true, false, None),
        ("rules.jsonl", 2, true, false, None),
        ("cyber_defensive_conversations.jsonl", 2, true, false, None),
        ("cyber_defensive_conversations_en.jsonl", 2, true, false, None),
        ("cloud_security_sft.jsonl", 2, true, false, None),
        ("cloud_security_sft_en.jsonl", 2, true, false, None),
        ("technical_indonesian_sft.jsonl", 2, true, false, None),
        ("mesosfer_cyber_core_v5.jsonl", 2, true, false, None),
        ("instruction_following_conversations_en.jsonl", 1, true, false, Some(3_000)),
        ("real_agentic_tool_calling_sft.jsonl", 2, false, false, None),
        ("offensive_agentic_lab_sft.jsonl", 1, false, false, Some(600)),
    ];
    let has_ext_alpaca = selected_specs.iter().any(|s| s.name == "alpaca_indonesian");
    if args.include_alpaca_id && !has_ext_alpaca {
        local_specs.push(("alpaca_indonesian_sft.jsonl", 1, false, false, None));
    }

    let mut phase2_sources: Vec<(String, usize, PathBuf, bool, bool, bool, Option<usize>)> =
        Vec::new();
    for (fname, epochs, require_clean_ending, filter_agentic, max_rows) in local_specs {
        let p = repo_sft_dir.join(fname);
        if p.is_file() {
            // Local curated repo files bypass the 28K char cap (exact token len <= max_seq_len + 1 applies)
            phase2_sources.push((
                fname.to_string(),
                epochs,
                p,
                false,
                require_clean_ending,
                filter_agentic,
                max_rows,
            ));
        }
    }
    for (name, epochs, max_rows, path) in external_paths {
        let req_clean = name == "alpaca_gpt4_indonesian";
        phase2_sources.push((name, epochs, path, true, req_clean, false, Some(max_rows)));
    }

    // Phase 2: Stream one source at a time -> multi-core Rayon BPE -> flat TokenArena (no epoch clones)
    let t_tok = Instant::now();
    let mut train_arena = TokenArena::new();
    let mut train_order: Vec<usize> = Vec::new();
    let mut total_dropped = 0usize;

    for (name, epochs, path, apply_char_cap, require_clean_ending, filter_agentic, max_rows) in
        phase2_sources
    {
        let convs = match load_jsonl_conversations(
            &path,
            &re,
            apply_char_cap,
            require_clean_ending,
            filter_agentic,
            max_rows,
        ) {
            Ok(c) => c,
            Err(e) => {
                println!("  [WARN]  {:44} read failed: {e}", name);
                continue;
            }
        };
        if convs.is_empty() {
            continue;
        }
        let raw_len = convs.len();
        let encoded: Vec<Vec<u32>> = convs
            .par_iter()
            .filter_map(|m| tok.render_conversation_packed(m, args.max_seq_len))
            .collect();
        drop(convs);
        total_dropped += raw_len.saturating_sub(encoded.len());
        let src_toks: usize = encoded.iter().map(|d| d.len()).sum();
        let src_sups: usize = encoded
            .iter()
            .map(|d| d.iter().filter(|&&t| (t & SFT_UNSUP_BIT) == 0).count())
            .sum();
        let eff_toks = src_toks * epochs;
        let sup_pct = 100.0 * (src_sups as f64) / (src_toks.max(1) as f64);
        println!(
            "  [TOK]   {:44} {:7}/{:<7} convs x{} | eff_tok={:9} ({:4.1}% sup)",
            name,
            encoded.len(),
            raw_len,
            epochs,
            eff_toks,
            sup_pct,
        );
        let base_id = train_arena.docs.len();
        for doc in &encoded {
            train_arena.push(doc);
        }
        let added = encoded.len();
        drop(encoded);
        train_order.reserve(added * epochs);
        for _ in 0..epochs {
            for id in base_id..base_id + added {
                train_order.push(id);
            }
        }
    }

    // Load held-out validation conversations (never in train; no char cap, exact token check)
    let mut val_arena = TokenArena::new();
    let mut val_order: Vec<usize> = Vec::new();
    for vname in [
        "mesosfer_validation_conversations.jsonl",
        "mesosfer_validation_conversations_en.jsonl",
    ] {
        let p = repo_sft_dir.join(vname);
        if p.is_file() {
            if let Ok(cs) = load_jsonl_conversations(&p, &re, false, false, false, None) {
                let raw_len = cs.len();
                let encoded: Vec<Vec<u32>> = cs
                    .par_iter()
                    .filter_map(|m| tok.render_conversation_packed(m, args.max_seq_len))
                    .collect();
                println!("  [VAL]   {:44} {:7}/{:<7} convs", vname, encoded.len(), raw_len);
                for doc in &encoded {
                    let id = val_arena.push(doc);
                    val_order.push(id);
                }
            }
        }
    }

    // Deterministic shuffle of train mixture
    let mut rng = StdRng::seed_from_u64(42);
    train_order.shuffle(&mut rng);

    // Always carve 128 disjoint holdout conversations from the diverse mixture (when large enough)
    // so val_bpb measures genuine unseen generalization across coding, tools, ID, and reasoning.
    let holdout_target = if val_order.is_empty() && train_order.len() > 20 {
        (train_order.len() / 100).clamp(16, 512)
    } else if train_order.len() > 1000 {
        128
    } else {
        0
    };
    if holdout_target > 0 {
        let mut carved_set: FxHashSet<usize> = FxHashSet::default();
        for &id in train_order.iter().rev() {
            if carved_set.insert(id) {
                let vid = val_arena.push(train_arena.slice(id));
                val_order.push(vid);
                if carved_set.len() >= holdout_target {
                    break;
                }
            }
        }
        train_order.retain(|id| !carved_set.contains(id));
        println!(
            "[FAST_SFT] Carved {} disjoint holdout convs into val (total val={})",
            carved_set.len(),
            val_order.len()
        );
    }

    if train_order.is_empty() {
        let _ = fs::remove_dir_all(&tmp_dl_dir);
        return Err(anyhow!("No valid SFT training conversations produced"));
    }

    // Remove any stale .tok.bin/.tok.idx files in output_dir
    for entry in fs::read_dir(&args.output_dir)? {
        let p = entry?.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name.ends_with(".tok.bin") || name.ends_with(".tok.idx") {
                let _ = fs::remove_file(&p);
            }
        }
    }

    // Write strided train_sft_XX + val_sft_00 binary shards
    let n_shards = args.train_shards.max(1).min(train_order.len());
    let mut total_train_tokens = 0u64;
    let mut total_sup_tokens = 0u64;
    for s in 0..n_shards {
        let shard_ids: Vec<usize> = train_order
            .iter()
            .skip(s)
            .step_by(n_shards)
            .copied()
            .collect();
        let (_, toks, sups) = write_pretok_shard_from_arena(
            &args.output_dir,
            &format!("train_sft_{s:02}"),
            &train_arena,
            &shard_ids,
            tok.bos,
            tok.vocab_size,
        )?;
        total_train_tokens += toks;
        total_sup_tokens += sups;
    }

    let (val_docs, val_tokens, _) = write_pretok_shard_from_arena(
        &args.output_dir,
        "val_sft_00",
        &val_arena,
        &val_order,
        tok.bos,
        tok.vocab_size,
    )?;

    let _ = fs::remove_dir_all(&tmp_dl_dir);

    println!(
        "[FAST_SFT] COMPLETE in {:.1}s (tokenize+write {:.1}s) | train={} convs ({} unique, {} tok, {:.1}% supervised, {} shards) | val={} convs ({} tok) | dropped_overlen={}",
        t_start.elapsed().as_secs_f64(),
        t_tok.elapsed().as_secs_f64(),
        train_order.len(),
        train_arena.docs.len(),
        total_train_tokens,
        100.0 * (total_sup_tokens as f64) / (total_train_tokens.max(1) as f64),
        n_shards,
        val_docs,
        val_tokens,
        total_dropped,
    );
    Ok(())
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{
        ListBuilder, MapBuilder, StringBuilder, StringDictionaryBuilder, StructBuilder,
    };
    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use parquet::arrow::ArrowWriter;
    use serde_json::json;

    #[test]
    fn test_converters_and_think_normalization() {
        let re = ConvertersRegex::new();

        // 1. <think> prefix normalization
        let row_think = json!({
            "messages": [
                {"role": "user", "content": "Explain SQLi"},
                {"role": "assistant", "content": "<think>Check parameterization.</think>Use prepared statements."}
            ]
        });
        let m1 = convert_row(&row_think, Fmt::Messages, &re).unwrap();
        assert_eq!(m1.len(), 2);
        assert_eq!(
            m1[1].content,
            MsgContent::Parts(vec![
                Part { kind: "think".into(), text: "Check parameterization.".into() },
                Part { kind: "text".into(), text: "Use prepared statements.".into() },
            ])
        );

        // 2. AquilaX reserved tokens -> native think/text parts
        let row_aq = json!({
            "messages": [
                {"role": "user", "content": "Audit this C code"},
                {"role": "assistant", "content": "<|reserved_special_token_0|>Buffer overflow in strcpy<|reserved_special_token_1|>Replace with strncpy."}
            ]
        });
        let m2 = convert_row(&row_aq, Fmt::AquilaxReasoning, &re).unwrap();
        assert_eq!(
            m2[1].content,
            MsgContent::Parts(vec![
                Part { kind: "think".into(), text: "Buffer overflow in strcpy".into() },
                Part { kind: "text".into(), text: "Replace with strncpy.".into() },
            ])
        );

        // 3. ShareGPT tool_call XML -> tool + tool_output parts
        let row_hermes = json!({
            "conversations": [
                {"from": "system", "value": "Tools: whois"},
                {"from": "human", "value": "Lookup example.com"},
                {"from": "gpt", "value": "Checking now.<tool_call>{\"name\":\"whois\",\"arguments\":{\"domain\":\"example.com\"}}</tool_call>"},
                {"from": "tool", "value": "<tool_response>IANA Reserved</tool_response>"},
                {"from": "gpt", "value": "example.com is IANA reserved."}
            ]
        });
        let m3 = convert_row(&row_hermes, Fmt::ShareGptToolCalls, &re).unwrap();
        assert_eq!(m3.len(), 2);
        assert!(matches!(&m3[0].content, MsgContent::Text(t) if t.contains("Tools: whois")));
        if let MsgContent::Parts(ps) = &m3[1].content {
            assert_eq!(ps.len(), 4);
            assert_eq!(ps[0].kind, "text");
            assert_eq!(ps[1].kind, "tool");
            assert_eq!(ps[2].kind, "tool_output");
            assert_eq!(ps[2].text, "IANA Reserved");
            assert_eq!(ps[3].kind, "text");
        } else {
            panic!("Expected multipart assistant content");
        }

        // 4. OpenAI tool_calls + reasoning_content
        let row_oai = json!({
            "tools": [{"function": {"name": "shell", "description": "Run command"}}],
            "messages": [
                {"role": "user", "content": "List files"},
                {
                    "role": "assistant",
                    "reasoning_content": "Run ls",
                    "content": "",
                    "tool_calls": [{"function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}}]
                },
                {"role": "tool", "content": "main.rs"},
                {"role": "assistant", "content": "Found main.rs"}
            ]
        });
        let m4 = convert_row(&row_oai, Fmt::OpenAiToolCalls, &re).unwrap();
        assert_eq!(m4.len(), 2);
        if let MsgContent::Parts(ps) = &m4[1].content {
            assert_eq!(ps.iter().map(|p| p.kind.as_str()).collect::<Vec<_>>(), vec!["think", "tool", "tool_output", "text"]);
        } else {
            panic!("Expected multipart OpenAI tool_calls content");
        }
    }

    #[test]
    fn test_arrow_nested_list_struct_parquet_roundtrip() {
        let fields = Fields::from(vec![
            Field::new("role", DataType::Utf8, false),
            Field::new("content", DataType::Utf8, false),
        ]);
        let struct_builder = StructBuilder::new(
            fields.clone(),
            vec![Box::new(StringBuilder::new()), Box::new(StringBuilder::new())],
        );
        let mut list_builder = ListBuilder::new(struct_builder);

        {
            let sb = list_builder.values();
            sb.field_builder::<StringBuilder>(0).unwrap().append_value("user");
            sb.field_builder::<StringBuilder>(1).unwrap().append_value("What is XSS?");
            sb.append(true);
            sb.field_builder::<StringBuilder>(0).unwrap().append_value("assistant");
            sb.field_builder::<StringBuilder>(1).unwrap().append_value("Cross-Site Scripting.");
            sb.append(true);
        }
        list_builder.append(true);
        let list_arr = list_builder.finish();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "messages",
            list_arr.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list_arr)]).unwrap();
        let mut pq_buf = Vec::new();
        {
            let mut w = ArrowWriter::try_new(&mut pq_buf, schema, None).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        }

        let reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(pq_buf))
            .unwrap()
            .build()
            .unwrap();
        let re = ConvertersRegex::new();
        let mut decoded = Vec::new();
        for b in reader {
            let b = b.unwrap();
            let mut map = Map::new();
            map.insert("messages".into(), arrow_value_at(b.column(0).as_ref(), 0));
            decoded.push(convert_row(&Value::Object(map), Fmt::Messages, &re).unwrap());
        }
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].len(), 2);
        assert_eq!(decoded[0][0].role, "user");
        assert_eq!(decoded[0][1].role, "assistant");
    }

    #[test]
    fn test_render_conversation_mask_bits() {
        let mut encoder: FxHashMap<Vec<u8>, Rank> = FxHashMap::default();
        for b in 0u8..=255u8 {
            encoder.insert(vec![b], b as Rank);
        }
        let mut specials: FxHashMap<String, Rank> = FxHashMap::default();
        let names = [
            "<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>",
            "<|assistant_end|>", "<|think_start|>", "<|think_end|>",
            "<|output_start|>", "<|output_end|>", "<|tool_start|>", "<|tool_end|>",
        ];
        for (i, n) in names.iter().enumerate() {
            specials.insert((*n).to_string(), 256 + i as Rank);
        }
        let bpe = CoreBPE::new(encoder, specials.clone(), r".|\n").unwrap();
        let tok = SftTokenizer {
            bpe,
            vocab_size: 267,
            bos: 256,
            user_start: 257,
            user_end: 258,
            assistant_start: 259,
            assistant_end: 260,
            think_start: Some(261),
            think_end: Some(262),
            output_start: Some(263),
            output_end: Some(264),
            tool_start: Some(265),
            tool_end: Some(266),
        };

        let conv = vec![
            Message { role: "user".into(), content: MsgContent::Text("Hi".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "think".into(), text: "T".into() },
                    Part { kind: "tool".into(), text: "C".into() },
                    Part { kind: "tool_output".into(), text: "O".into() },
                    Part { kind: "text".into(), text: "Ok".into() },
                ]),
            },
        ];
        let packed = tok.render_conversation_packed(&conv, 64).unwrap();
        // Unsupervised prefix: bos, user_start, 'H', 'i', user_end, assistant_start
        for &x in &packed[0..6] {
            assert_ne!(x & SFT_UNSUP_BIT, 0, "Expected unsup bit on prefix token {x}");
        }
        // Supervised think+tool: think_start, 'T', think_end, tool_start, 'C', tool_end
        for &x in &packed[6..12] {
            assert_eq!(x & SFT_UNSUP_BIT, 0, "Expected supervised think/tool token {x}");
        }
        // Unsupervised tool_output: output_start, 'O', output_end
        for &x in &packed[12..15] {
            assert_ne!(x & SFT_UNSUP_BIT, 0, "Expected unsup bit on tool_output token {x}");
        }
        // Supervised final text + assistant_end: 'O', 'k', assistant_end
        for &x in &packed[15..18] {
            assert_eq!(x & SFT_UNSUP_BIT, 0, "Expected supervised answer/end token {x}");
        }
        assert_eq!(*packed.last().unwrap(), 260);
    }

    #[test]
    fn test_audit_regressions_tool_order_validation_and_fallbacks() {
        let re = ConvertersRegex::new();

        // 1. Tool-call JSON MUST serialize {"name":...,"arguments":...} (never alphabetical {"arguments":...})
        let row_fc = json!({
            "query": "Scan port 80",
            "answers": [{"name": "nmap", "arguments": {"port": 80}}]
        });
        let m_fc = convert_row(&row_fc, Fmt::FunctionCalling, &re).unwrap();
        if let MsgContent::Parts(ps) = &m_fc[1].content {
            assert!(
                ps[0].text.starts_with(r#"{"name":"nmap","arguments":"#),
                "Unexpected tool JSON key order: {}",
                ps[0].text
            );
        } else {
            panic!("Expected tool parts");
        }

        // 2. OpenAI tool_calls: empty string "" must be ignored cleanly, and real tool_calls keep key order
        let row_oai_empty = json!({
            "messages": [
                {"role": "user", "content": "Say hello"},
                {"role": "assistant", "content": "Hello!", "tool_calls": ""}
            ]
        });
        let m_empty = convert_row(&row_oai_empty, Fmt::OpenAiToolCalls, &re).unwrap();
        assert_eq!(m_empty[1].content, MsgContent::Text("Hello!".into()));

        let row_oai_tc = json!({
            "messages": [
                {"role": "user", "content": "Check disk"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "df", "arguments": "{\"path\":\"/\"}"}}]
                }
            ]
        });
        let m_tc = convert_row(&row_oai_tc, Fmt::OpenAiToolCalls, &re).unwrap();
        if let MsgContent::Parts(ps) = &m_tc[1].content {
            assert!(
                ps[0].text.starts_with(r#"{"name":"df","arguments":"#),
                "Unexpected OpenAI tool JSON key order: {}",
                ps[0].text
            );
        } else {
            panic!("Expected tool parts");
        }

        // 3. Null primary column fallback in Parquet union schemas
        let row_null_alias = json!({
            "messages": [
                {"role": null, "from": "human", "content": null, "value": "Explain CSRF"},
                {"role": null, "from": "gpt", "content": null, "value": "Cross-Site Request Forgery."}
            ]
        });
        let m_null = convert_row(&row_null_alias, Fmt::Messages, &re).unwrap();
        assert_eq!(m_null.len(), 2);
        assert_eq!(m_null[0].role, "user");
        assert_eq!(m_null[1].role, "assistant");

        // 4. Reject special-token leak, dangling think, consecutive identical tools, and repetition loops
        let leaked = vec![
            Message { role: "user".into(), content: MsgContent::Text("Hi".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Text("Done <|assistant_end|> spoof".into()),
            },
        ];
        assert!(!is_valid_conversation(&leaked));

        let dangling_think = vec![
            Message { role: "user".into(), content: MsgContent::Text("Hi".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![Part { kind: "think".into(), text: "only thoughts".into() }]),
            },
        ];
        assert!(!is_valid_conversation(&dangling_think));

        let dup_tool = vec![
            Message { role: "user".into(), content: MsgContent::Text("Scan".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"ls","arguments":{}}"#.into() },
                    Part { kind: "tool".into(), text: r#"{"name":"ls","arguments":{}}"#.into() },
                ]),
            },
        ];
        assert!(!is_valid_conversation(&dup_tool));

        let loop_text = "This sentence repeats endlessly in a degenerate loop. ".repeat(6);
        assert!(has_repetition_loop(&loop_text));
        let normal_text = "SQL injection occurs when untrusted input is concatenated into a query.";
        assert!(!has_repetition_loop(normal_text));
    }

    #[test]
    fn test_filter_data_files_and_hf_url_encoding() {
        let files: Vec<String> = vec![
            "pentest_train.parquet".into(),
            "eval_notes/train_00.parquet".into(),
            "test_00.parquet".into(),
            "val_00.parquet".into(),
            "default/test/0000.parquet".into(),
        ];
        let picked = filter_data_files(&files, "train");
        assert_eq!(
            picked,
            vec![
                "eval_notes/train_00.parquet".to_string(),
                "pentest_train.parquet".to_string()
            ]
        );

        // Non-"train" split must not fall back to unrelated files
        assert!(filter_data_files(&files, "knowledge_agent").is_empty());

        // Percent-encode path segments while preserving '/'
        assert_eq!(
            encode_hf_path("my folder/file #1 (v2).parquet"),
            "my%20folder/file%20%231%20%28v2%29.parquet"
        );
    }

    #[test]
    fn test_arrow_map_and_dictionary_decoders() {
        // DictionaryArray<Int32Type>
        let mut dict_builder = StringDictionaryBuilder::<Int32Type>::new();
        dict_builder.append_value("assistant");
        dict_builder.append_value("user");
        let dict_arr = dict_builder.finish();
        assert_eq!(arrow_value_at(&dict_arr, 0), Value::String("assistant".into()));
        assert_eq!(arrow_value_at(&dict_arr, 1), Value::String("user".into()));

        // MapArray<Utf8, Utf8>
        let mut map_builder = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
        map_builder.keys().append_value("role");
        map_builder.values().append_value("user");
        map_builder.keys().append_value("content");
        map_builder.values().append_value("Hello");
        map_builder.append(true).unwrap();
        let map_arr = map_builder.finish();
        let decoded = arrow_value_at(&map_arr, 0);
        assert_eq!(decoded.get("role").and_then(|v| v.as_str()), Some("user"));
        assert_eq!(decoded.get("content").and_then(|v| v.as_str()), Some("Hello"));
    }

    #[test]
    fn test_clean_sft_v2_hygiene_and_tool_prompt_injection() {
        let re = ConvertersRegex::new();

        // 1. Auto-inject Available tools: header on first user turn when missing, preserving order
        let raw_tool_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text("Check service ports".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ss -tlnp"}}"#.into() },
                    Part { kind: "tool_output".into(), text: "8080".into() },
                    Part { kind: "tool".into(), text: r#"{"name":"http_probe","arguments":{"url":"http://127.0.0.1:8080"}}"#.into() },
                    Part { kind: "tool_output".into(), text: "200 OK".into() },
                    Part { kind: "text".into(), text: "Port 8080 is listening and returns HTTP 200.".into() },
                ]),
            },
        ];
        let injected = sanitize_and_validate(raw_tool_conv, &re, false).unwrap();
        assert_eq!(
            injected[0].content,
            MsgContent::Text(
                "Check service ports\n\nAvailable tools:\n- terminal (arguments: command)\n- http_probe (arguments: url)".into()
            )
        );

        // Must NOT duplicate Available tools: if already declared in system or user message
        let already_declared = vec![
            Message { role: "system".into(), content: MsgContent::Text("Available tools:\n- nmap_scan".into()) },
            Message { role: "user".into(), content: MsgContent::Text("Scan 10.0.0.5".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"nmap_scan","arguments":{"target":"10.0.0.5"}}"#.into() },
                ]),
            },
        ];
        let kept = sanitize_and_validate(already_declared, &re, false).unwrap();
        assert_eq!(kept[1].content, MsgContent::Text("Scan 10.0.0.5".into()));

        // Empty user prompt must still be rejected even when assistant uses tools
        let empty_user = vec![
            Message { role: "user".into(), content: MsgContent::Text("   ".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ls"}}"#.into() },
                ]),
            },
        ];
        assert!(sanitize_and_validate(empty_user, &re, false).is_none());

        // 2. Reject duplicate tool retry loop across tool_output + think, allow after intermediate text
        let dup_retry = vec![
            Message { role: "user".into(), content: MsgContent::Text("List files".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ls"}}"#.into() },
                    Part { kind: "tool_output".into(), text: "Error".into() },
                    Part { kind: "think".into(), text: "Let me try again.".into() },
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ls"}}"#.into() },
                ]),
            },
        ];
        assert!(!is_valid_conversation(&dup_retry));

        let reset_by_text = vec![
            Message { role: "user".into(), content: MsgContent::Text("List files".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ls"}}"#.into() },
                    Part { kind: "tool_output".into(), text: "ok".into() },
                    Part { kind: "text".into(), text: "Checking again after update.".into() },
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"ls"}}"#.into() },
                ]),
            },
        ];
        assert!(is_valid_conversation(&reset_by_text));

        // 3. Clean ending filter for truncated gemini_teacher rows
        let truncated = vec![
            Message { role: "user".into(), content: MsgContent::Text("Jelaskan XSS".into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("XSS terjadi ketika aplikasi web meneri".into()) },
        ];
        assert!(!has_clean_ending(&truncated));
        let complete = vec![
            Message { role: "user".into(), content: MsgContent::Text("Jelaskan XSS".into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("Gunakan CSP dan output encoding.".into()) },
        ];
        assert!(has_clean_ending(&complete));

        // 4. Agentic transcript contamination filter (PowerShell + internal repo paths)
        let ps_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text("Cek file".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"Get-Content foo.txt"}}"#.into() },
                ]),
            },
        ];
        assert!(has_agentic_transcript_contamination(&ps_conv));

        let internal_leak = vec![
            Message { role: "user".into(), content: MsgContent::Text("Cek bug".into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("Buka mesosfer/model/gpt.py dan .agents/skills/foo.".into()) },
        ];
        assert!(has_agentic_transcript_contamination(&internal_leak));

        let clean_linux = vec![
            Message { role: "user".into(), content: MsgContent::Text("Check python version".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "tool".into(), text: r#"{"name":"terminal","arguments":{"command":"python3 --version"}}"#.into() },
                    Part { kind: "tool_output".into(), text: "Python 3.12.3".into() },
                    Part { kind: "text".into(), text: "Python 3.12.3 is installed.".into() },
                ]),
            },
        ];
        assert!(!has_agentic_transcript_contamination(&clean_linux));
    }

    #[test]
    fn test_qyrou_parquet_revision_and_streaming_jsonl_cap() {
        // 1. qyrou_reasoning must use sharded refs/convert/parquet to prevent OOM on 3.67M-row main file
        let reg = source_registry();
        let qyrou = reg.iter().find(|s| s.name == "qyrou_reasoning").expect("qyrou_reasoning in registry");
        assert_eq!(qyrou.revision, Some("refs/convert/parquet"));

        // 2. Streaming JSONL reader stops immediately at spec.max_rows without consuming trailing stream
        struct CappedStream {
            lines: Vec<String>,
            idx: usize,
            reads: usize,
        }
        impl Read for CappedStream {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.idx >= self.lines.len() {
                    return Ok(0);
                }
                self.reads += 1;
                let bytes = self.lines[self.idx].as_bytes();
                let n = bytes.len().min(buf.len());
                buf[..n].copy_from_slice(&bytes[..n]);
                self.idx += 1;
                Ok(n)
            }
        }

        let mut lines = Vec::new();
        for i in 0..20 {
            lines.push(format!(
                r#"{{"question":"What is port {}?","reasoning":"Check service {}","answer":"Service {}."}}"#,
                i, i, i
            ) + "\n");
        }
        let mut spec = qyrou.clone();
        spec.max_rows = 3;
        let re = ConvertersRegex::new();
        let mut seen = FxHashSet::default();
        let mut count = 0usize;
        let tmp_path = std::env::temp_dir().join(format!("fast_sft_stream_test_{}.jsonl", std::process::id()));
        let mut writer = BufWriter::new(File::create(&tmp_path).unwrap());
        let mut stream = CappedStream { lines, idx: 0, reads: 0 };
        ingest_jsonl_reader(&mut stream, &spec, &re, &mut seen, &mut count, &mut writer).unwrap();
        writer.flush().unwrap();
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(count, 3);
        assert!(stream.idx < 10, "Expected early stop after max_rows, consumed {} lines", stream.idx);
    }

    #[test]
    fn test_hermes_xml_tools_to_mesosfer_available_tools() {
        let re = ConvertersRegex::new();
        let hermes_prompt = concat!(
            "You are a function calling AI model. You are provided with function signatures within <tools></tools> XML tags. ",
            "Here are the available tools: <tools> [",
            r#"{"type":"function","function":{"name":"nmap_scan","description":"Scan TCP ports on an authorized host","parameters":{"type":"object","properties":{"target":{"type":"string"},"ports":{"type":"string"}}}}},"#,
            r#"{"type":"function","function":{"name":"whois_lookup","description":"Look up domain registration info","parameters":{"type":"object","properties":{"domain":{"type":"string"}}}}}"#,
            "] </tools> Use the following pydantic model json schema for each tool call:\n",
            "<tool_call>\n{\"arguments\": <args-dict>, \"name\": <function-name>}\n</tool_call>\n\n",
            "Check open ports on 10.0.0.5."
        );
        let conv = vec![
            Message { role: "user".into(), content: MsgContent::Text(hermes_prompt.into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part {
                        kind: "tool".into(),
                        text: r#"{"name":"nmap_scan","arguments":{"target":"10.0.0.5","ports":"1-1024"}}"#.into(),
                    },
                ]),
            },
        ];
        let cleaned = sanitize_and_validate(conv, &re, false).unwrap();
        assert_eq!(
            cleaned[0].content,
            MsgContent::Text(
                "Check open ports on 10.0.0.5.\n\nAvailable tools:\n- nmap_scan: Scan TCP ports on an authorized host (arguments: ports, target)\n- whois_lookup: Look up domain registration info (arguments: domain)".into()
            )
        );

        // Multi-line pretty-printed JSON objects inside <tools>...</tools> with plain-text (no-tool) assistant reply
        let multiline_prompt = concat!(
            "You are provided with function signatures within <tools></tools> XML tags.\n",
            "<tools>\n",
            "{\n  \"name\": \"dns_lookup\",\n  \"description\": \"Resolve DNS records\",\n  \"parameters\": {\n    \"type\": \"object\",\n    \"properties\": {\"host\": {\"type\": \"string\"}}\n  }\n}\n",
            "{\n  \"name\": \"ping_host\",\n  \"description\": \"Check ICMP reachability\",\n  \"parameters\": {\n    \"type\": \"object\",\n    \"properties\": {\"ip\": {\"type\": \"string\"}}\n  }\n}\n",
            "</tools>\n\n",
            "What is TLS 1.3?"
        );
        let no_tool_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text(multiline_prompt.into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("TLS 1.3 is a cryptographic transport protocol.".into()) },
        ];
        let cleaned_no_tool = sanitize_and_validate(no_tool_conv, &re, false).unwrap();
        assert_eq!(
            cleaned_no_tool[0].content,
            MsgContent::Text(
                "What is TLS 1.3?\n\nAvailable tools:\n- dns_lookup: Resolve DNS records (arguments: host)\n- ping_host: Check ICMP reachability (arguments: ip)".into()
            )
        );
    }

    #[test]
    fn test_technical_indonesian_sft_loads_cleanly() {
        let re = ConvertersRegex::new();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/sft/technical_indonesian_sft.jsonl");
        let convs = load_jsonl_conversations(&path, &re, false, true, false, None)
            .expect("load technical_indonesian_sft.jsonl");
        assert_eq!(convs.len(), 300);

        // Primus-Reasoning Llama-3 reserved special tokens must normalize into native think + text Parts
        let primus_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text("Analyze SSH brute force.".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Text(
                    "<|reserved_special_token_0|>Okay, check auth.log.<|reserved_special_token_1|>Block the IP.".into(),
                ),
            },
        ];
        let norm_primus = sanitize_and_validate(primus_conv, &re, false).unwrap();
        assert_eq!(
            norm_primus[1].content,
            MsgContent::Parts(vec![
                Part { kind: "think".into(), text: "Okay, check auth.log.".into() },
                Part { kind: "text".into(), text: "Block the IP.".into() },
            ])
        );

        // Unclosed <|reserved_special_token_0|> must be rejected by FORBIDDEN_SPECIAL_TOKENS
        let broken_primus = vec![
            Message { role: "user".into(), content: MsgContent::Text("Analyze SSH brute force.".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Text("<|reserved_special_token_0|>leak without close".into()),
            },
        ];
        assert!(sanitize_and_validate(broken_primus, &re, false).is_none());

        // Hermes empty 0-tool preamble must strip to clean user query
        let zero_tools_prompt = concat!(
            "You are a function calling AI model. You are provided with function signatures within <tools></tools> XML tags. ",
            "Here are the available tools: <tools>\n[]\n</tools> Use the following pydantic schema:\n",
            "<tool_call>\n{tool_call}\n</tool_call>\n\nHello there!"
        );
        let zero_tools_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text(zero_tools_prompt.into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("Hi! How can I help?".into()) },
        ];
        let cleaned_zero = sanitize_and_validate(zero_tools_conv, &re, false).unwrap();
        assert_eq!(cleaned_zero[0].content, MsgContent::Text("Hello there!".into()));

        // Malformed non-JSON <tools> block must be dropped so raw schema/type:'string' never leaks
        let bad_tools_prompt = concat!(
            "You are a function calling AI model. <tools>{'bad': 'python_dict'}</tools> ",
            "<tool_call>\n{tool_call}\n</tool_call>\n\nCheck port 22."
        );
        let bad_tools_conv = vec![
            Message { role: "user".into(), content: MsgContent::Text(bad_tools_prompt.into()) },
            Message { role: "assistant".into(), content: MsgContent::Text("Checking port 22.".into()) },
        ];
        assert!(sanitize_and_validate(bad_tools_conv, &re, false).is_none());
    }

    #[test]
    fn test_v5_hygiene_guards_and_cyber_core_dataset() {
        let re = ConvertersRegex::new();

        // 1. All 198 curated zero-clone rows of mesosfer_cyber_core_v5.jsonl load cleanly with require_clean_ending=true
        let v5_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/sft/mesosfer_cyber_core_v5.jsonl");
        let v5_convs = load_jsonl_conversations(&v5_path, &re, false, true, false, None)
            .expect("load mesosfer_cyber_core_v5.jsonl");
        assert_eq!(v5_convs.len(), 198);

        // 2. Reversed JSON tool key order gets canonicalized & adjacent think parts merge cleanly
        let messy = vec![
            Message { role: "user".into(), content: MsgContent::Text("Check ports on 10.24.8.12.".into()) },
            Message {
                role: "assistant".into(),
                content: MsgContent::Parts(vec![
                    Part { kind: "think".into(), text: "Step 1.".into() },
                    Part { kind: "think".into(), text: "Step 2.".into() },
                    Part { kind: "tool".into(), text: r#"{"arguments":{"target":"10.24.8.12"},"name":"nmap_scan"}"#.into() },
                ]),
            },
        ];
        let cleaned = sanitize_and_validate(messy, &re, false).unwrap();
        if let MsgContent::Parts(ps) = &cleaned[1].content {
            assert_eq!(ps.len(), 2);
            assert_eq!(ps[0].kind, "think");
            assert_eq!(ps[0].text, "Step 1.\n\nStep 2.");
            assert_eq!(ps[1].kind, "tool");
            assert!(ps[1].text.starts_with(r#"{"name":"nmap_scan","arguments":"#));
        } else {
            panic!("Expected multipart content");
        }

        // 3. Double Available tools: prompt must be rejected
        let dup_tools = vec![
            Message {
                role: "user".into(),
                content: MsgContent::Text("Scan host.\n\nAvailable tools:\n- a\n\nAvailable tools:\n- b".into()),
            },
            Message { role: "assistant".into(), content: MsgContent::Text("Done.".into()) },
        ];
        assert!(sanitize_and_validate(dup_tools, &re, false).is_none());

        // 4. OpenAI tool_calls appends Available tools: AFTER user query with (arguments: ...)
        let row_oai = json!({
            "tools": [{"function": {"name": "nmap_scan", "description": "Scan ports", "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}}}],
            "messages": [
                {"role": "user", "content": "Check 10.24.8.12"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "nmap_scan", "arguments": "{\"target\":\"10.24.8.12\"}"}}]}
            ]
        });
        let m_oai = convert_row(&row_oai, Fmt::OpenAiToolCalls, &re).unwrap();
        assert_eq!(
            m_oai[0].content,
            MsgContent::Text("Check 10.24.8.12\n\nAvailable tools:\n- nmap_scan: Scan ports (arguments: target)".into())
        );

        // 5. Truncated markdown headers ending in * or : must fail ends_cleanly_str
        assert!(!ends_cleanly_str("**4. Contoh Implementasi**"));
        assert!(!ends_cleanly_str("Berikut contohnya:"));
        assert!(ends_cleanly_str("Gunakan Content-Security-Policy."));
    }
}
