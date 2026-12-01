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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, Int8Array,
    LargeListArray, LargeStringArray, ListArray, StringArray, StringViewArray, StructArray,
    UInt16Array, UInt32Array, UInt64Array, UInt8Array,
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
use serde_json::{json, Map, Number, Value};
use tiktoken_rs::{CoreBPE, Rank};

const MAX_SFT_CONV_CHARS: usize = 28_000;
const TOK_BIN_MAGIC: &[u8; 8] = b"NCTOKBIN";
const TOK_IDX_MAGIC: &[u8; 8] = b"NCTOKIDX";
const NCTK_MAGIC: &[u8; 4] = b"NCTK";
const FORMAT_VERSION: u32 = 1;
const HEADER_LEN: usize = 32;
const SFT_UNSUP_BIT: u32 = 0x4000_0000;

const DEFAULT_SOURCES: &str = concat!(
    "primus_instruct,primus_reasoning,aquilax_security_reasoning,vyber_cybersec,",
    "cybernative_vuln_dpo,tiamz_cybersec,trendyol_cyber_sft,hermes_func_calling,",
    "kimi_k3_traces,code_feedback"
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

    /// Include 1 epoch of local alpaca_indonesian_sft.jsonl (already in repo)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    include_alpaca_id: bool,

    /// Max sequence length for SFT conversations (filters len <= max_seq_len + 1)
    #[arg(long, default_value_t = 8192)]
    max_seq_len: usize,

    /// Number of parallel HTTP download / parse worker threads
    #[arg(long, default_value_t = 12)]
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
            max_rows: 100_000,
            gated: true,
            epochs: 1,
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
            max_rows: 50_000,
            gated: true,
            epochs: 1,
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
            max_rows: 18_282,
            gated: true,
            epochs: 2,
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
            epochs: 2,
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
            max_rows: 53_000,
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
            max_rows: 20_000,
            gated: false,
            epochs: 3,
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
            max_rows: 20_000,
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
            max_rows: 50_000,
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
            fmt: Fmt::Messages,
            output_file: "alpaca_gpt4_indonesian_sft.jsonl",
            max_rows: 52_000,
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
            max_rows: 99_000,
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
            revision: None,
            split: "train",
            data_files: &[],
            fmt: Fmt::ReasoningTrace,
            output_file: "qyrou_reasoning_sft.jsonl",
            max_rows: 50_000,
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
            max_rows: 50_000,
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
                r"(?s)^\s*(?:<think>|<thinking>|<\|begin_of_thought\|>)\s*(.*?)\s*(?:</think>|</thinking>|<\|end_of_thought\|>)\s*(.+)$",
            )
            .unwrap(),
            think_only: Regex::new(
                r"(?s)^\s*(?:<think>|<thinking>|<\|begin_of_thought\|>)\s*(.*?)\s*(?:</think>|</thinking>|<\|end_of_thought\|>)\s*$",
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
            MsgContent::Text(s) => s.len(),
            MsgContent::Parts(ps) => ps.iter().map(|p| p.text.len()).sum(),
        })
        .sum()
}

fn is_valid_conversation(msgs: &[Message]) -> bool {
    if msgs.len() < 2 {
        return false;
    }
    let start_idx = if msgs[0].role == "system" { 1 } else { 0 };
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
                if s.trim().is_empty() {
                    return false;
                }
            }
            MsgContent::Parts(ps) => {
                if expected == "user" || ps.is_empty() {
                    return false;
                }
                for p in ps {
                    if !matches!(p.kind.as_str(), "text" | "think" | "tool" | "tool_output") {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn sanitize_and_validate(mut msgs: Vec<Message>, re: &ConvertersRegex) -> Option<Vec<Message>> {
    for m in &mut msgs {
        if m.role == "assistant" {
            let old = std::mem::replace(&mut m.content, MsgContent::Text(String::new()));
            m.content = normalize_assistant_thinking(old, re);
        }
    }
    if !is_valid_conversation(&msgs) {
        return None;
    }
    if conversation_char_len(&msgs) > MAX_SFT_CONV_CHARS {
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
        let role_raw = obj
            .get("role")
            .or_else(|| obj.get("from"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let role = match normalize_role(role_raw) {
            Some(r) => r,
            None => continue,
        };
        let content = obj
            .get("content")
            .or_else(|| obj.get("value"))
            .or_else(|| obj.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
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
    if let Some(Value::Array(arr)) = obj
        .get("chosen")
        .or_else(|| obj.get("accepted"))
        .or_else(|| obj.get("response"))
    {
        return convert_raw_messages(arr);
    }
    let prompt = get_str(obj, &["prompt", "instruction", "question"])?;
    let chosen = get_str(obj, &["chosen", "accepted", "response"])?;
    Some(vec![
        Message { role: "user".into(), content: MsgContent::Text(prompt.trim().into()) },
        Message { role: "assistant".into(), content: MsgContent::Text(chosen.trim().into()) },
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
    let raw = extract_messages_array(obj)?;
    let mut out = Vec::new();
    for item in raw {
        let m = item.as_object()?;
        let role_raw = m
            .get("role")
            .or_else(|| m.get("from"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let role = match normalize_role(role_raw) {
            Some(r) => r,
            None => continue,
        };
        let content = m
            .get("content")
            .or_else(|| m.get("value"))
            .or_else(|| m.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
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
            if let Some(to) = t.as_object() {
                if let Some(name) = to.get("name").and_then(|v| v.as_str()) {
                    let desc = to
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if desc.is_empty() {
                        lines.push(format!("- {name}"));
                    } else {
                        lines.push(format!("- {name}: {desc}"));
                    }
                }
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
                let args = ao.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let call = json!({"name": name, "arguments": args});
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
    let name = obj.get("name")?.as_str()?;
    let args = match obj.get("arguments") {
        None => Value::Object(Map::new()),
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(_) => return None,
    };
    let call = json!({"name": name, "arguments": args});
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
        let role = to
            .get("from")
            .or_else(|| to.get("role"))
            .and_then(|v| v.as_str())?;
        let value = match to.get("value").or_else(|| to.get("content")).and_then(|v| v.as_str()) {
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
        let Some(to) = item.as_object() else {
            continue;
        };
        let fn_obj = to
            .get("function")
            .and_then(|f| f.as_object())
            .unwrap_or(to);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let desc = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if desc.is_empty() {
            lines.push(format!("- {name}"));
        } else {
            lines.push(format!("- {name}: {desc}"));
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
                    if !tools_hdr.is_empty() && !user_text.contains("Available tools:") {
                        pending_ctx.push(tools_hdr.clone());
                    }
                    if !pending_ctx.is_empty() {
                        let prefix = pending_ctx.join("\n\n");
                        user_text = format!("{prefix}\n\n{user_text}");
                        pending_ctx.clear();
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
                    if !tc_val.is_null() {
                        let parsed = maybe_parse_json(Some(tc_val))?;
                        let arr = parsed.as_array()?;
                        for call in arr {
                            let co = call.as_object()?;
                            let fn_obj = co.get("function").and_then(|v| v.as_object())?;
                            let name = fn_obj.get("name").and_then(|v| v.as_str())?;
                            let args_val = maybe_parse_json(fn_obj.get("arguments"))?;
                            if !args_val.is_object() {
                                return None;
                            }
                            let payload = json!({"name": name, "arguments": args_val});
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
    sanitize_and_validate(raw, re)
}

// =============================================================================
// Universal Arrow -> serde_json::Value Row Decoder (Nested List<Struct>, etc.)
// =============================================================================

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

fn load_hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(tok) = std::env::var(var) {
            let t = tok.trim().to_string();
            if !t.is_empty() && t != "your_hugging_face_token_here" {
                return Some(t);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/huggingface/token");
        if let Ok(tok) = fs::read_to_string(p) {
            let t = tok.trim().to_string();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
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
    let clean = subpath.trim_matches('/');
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
    // Filter by split name if any file matches the split token
    let split_low = split.to_ascii_lowercase();
    let split_matched: Vec<String> = cands
        .iter()
        .filter(|p| {
            let low = p.to_ascii_lowercase();
            low.contains(&split_low) && !low.contains("test") && !low.contains("val")
        })
        .cloned()
        .collect();
    if !split_matched.is_empty() {
        return split_matched;
    }
    let no_test: Vec<String> = cands
        .iter()
        .filter(|p| {
            let low = p.to_ascii_lowercase();
            !low.contains("test") && !low.contains("validation")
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
                    format!("https://huggingface.co/datasets/{}/resolve/main/{p}", spec.hf_name),
                )
            })
            .collect());
    }

    // 2. Explicit refs/convert/parquet or subset -> query HF auto-converted parquet branch first
    if spec.revision == Some("refs/convert/parquet") || spec.hf_subset.is_some() {
        let sub = match spec.hf_subset {
            Some(s) => format!("{s}/{}", spec.split),
            None => spec.split.to_string(),
        };
        if let Ok(files) = list_hf_tree(client, token, spec.hf_name, "refs%2Fconvert%2Fparquet", &sub) {
            let picked = filter_data_files(&files, spec.split);
            if !picked.is_empty() {
                return Ok(picked
                    .into_iter()
                    .map(|p| {
                        let url = format!(
                            "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{p}",
                            spec.hf_name
                        );
                        (p, url)
                    })
                    .collect());
            }
        }
    }

    // 3. Query tree/main
    if let Ok(files) = list_hf_tree(client, token, spec.hf_name, "main", "") {
        let picked = filter_data_files(&files, spec.split);
        if !picked.is_empty() {
            return Ok(picked
                .into_iter()
                .map(|p| {
                    let url = format!("https://huggingface.co/datasets/{}/resolve/main/{p}", spec.hf_name);
                    (p, url)
                })
                .collect());
        }
    }

    // 4. Fallback: HF auto-converted parquet branch (covers CSV/script-only repos)
    let files = list_hf_tree(client, token, spec.hf_name, "refs%2Fconvert%2Fparquet", "")?;
    let picked = filter_data_files(&files, spec.split);
    if picked.is_empty() {
        return Err(anyhow!("No supported data files found for {}", spec.hf_name));
    }
    Ok(picked
        .into_iter()
        .map(|p| {
            let url = format!(
                "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{p}",
                spec.hf_name
            );
            (p, url)
        })
        .collect())
}

fn download_bytes(client: &Client, token: Option<&str>, url: &str) -> Result<Bytes> {
    let mut last_err = None;
    for attempt in 0..4 {
        let mut req = client.get(url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        match req.send() {
            Ok(resp) if resp.status().is_success() => match resp.bytes() {
                Ok(b) => return Ok(b),
                Err(e) => last_err = Some(anyhow!("{e}")),
            },
            Ok(resp) => {
                let st = resp.status();
                last_err = Some(anyhow!("HTTP {st} for {url}"));
                if matches!(st.as_u16(), 401 | 403 | 404) {
                    break;
                }
            }
            Err(e) => last_err = Some(anyhow!("{e}")),
        }
        std::thread::sleep(Duration::from_millis(400 * (1 << attempt)));
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Download failed: {url}")))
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
    out_convs: &mut Vec<Vec<Message>>,
    writer: &mut BufWriter<File>,
) -> bool {
    if out_convs.len() >= spec.max_rows {
        return false;
    }
    let Some(msgs) = convert_row(val, spec.fmt, re) else {
        return true;
    };
    let Ok(line) = serde_json::to_string(&msgs) else {
        return true;
    };
    let h = hash_str(&line);
    if !seen.insert(h) {
        return true;
    }
    let _ = writeln!(writer, "{line}");
    out_convs.push(msgs);
    out_convs.len() < spec.max_rows
}

fn process_downloaded_file(
    path: &str,
    data: Bytes,
    spec: &SourceSpec,
    re: &ConvertersRegex,
    seen: &mut FxHashSet<u64>,
    out_convs: &mut Vec<Vec<Message>>,
    writer: &mut BufWriter<File>,
) -> Result<()> {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".parquet") {
        let builder = ParquetRecordBatchReaderBuilder::try_new(data)?;
        let reader = builder.with_batch_size(2048).build()?;
        for batch_res in reader {
            if out_convs.len() >= spec.max_rows {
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
                if !ingest_value_row(&Value::Object(map), spec, re, seen, out_convs, writer) {
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    // Handle .jsonl, .json, .jsonl.gz, .json.gz
    let raw_bytes: Vec<u8> = if low.ends_with(".gz") {
        let mut gz = MultiGzDecoder::new(&data[..]);
        let mut dec = Vec::new();
        gz.read_to_end(&mut dec)?;
        dec
    } else {
        data.to_vec()
    };

    let first_non_ws = raw_bytes
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace());

    if first_non_ws == Some(b'[') {
        let arr: Vec<Value> = serde_json::from_slice(&raw_bytes)?;
        for val in &arr {
            if !ingest_value_row(val, spec, re, seen, out_convs, writer) {
                break;
            }
        }
    } else {
        let br = BufReader::new(&raw_bytes[..]);
        for line_res in br.lines() {
            if out_convs.len() >= spec.max_rows {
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
                if !ingest_value_row(&val, spec, re, seen, out_convs, writer) {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn load_jsonl_conversations(path: &Path, re: &ConvertersRegex) -> Result<Vec<Vec<Message>>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let br = BufReader::with_capacity(512 * 1024, f);
    let mut out = Vec::new();
    for line_res in br.lines() {
        let Ok(line) = line_res else { continue };
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Ok(msgs) = serde_json::from_str::<Vec<Message>>(s) {
            if let Some(valid) = sanitize_and_validate(msgs, re) {
                out.push(valid);
            }
        }
    }
    Ok(out)
}

fn fetch_or_load_external_source(
    client: &Client,
    token: Option<&str>,
    spec: &SourceSpec,
    repo_sft_dir: &Path,
    cache_dir: &Path,
    re: &ConvertersRegex,
) -> (String, usize, Vec<Vec<Message>>) {
    let t0 = Instant::now();
    // 1. Check cache_dir or repo/data/sft first
    for cand in [cache_dir.join(spec.output_file), repo_sft_dir.join(spec.output_file)] {
        if cand.is_file() && fs::metadata(&cand).map(|m| m.len() > 0).unwrap_or(false) {
            if let Ok(convs) = load_jsonl_conversations(&cand, re) {
                if !convs.is_empty() {
                    println!(
                        "  [CACHE] {:28} {:7} convs ({:.1}s) <- {}",
                        spec.name,
                        convs.len(),
                        t0.elapsed().as_secs_f64(),
                        cand.display()
                    );
                    return (spec.name.to_string(), spec.epochs, convs);
                }
            }
        }
    }

    if spec.gated && token.is_none() {
        println!("  [SKIP]  {:28} gated dataset requires HF_TOKEN", spec.name);
        return (spec.name.to_string(), spec.epochs, Vec::new());
    }

    let urls = match resolve_source_urls(client, token, spec) {
        Ok(u) => u,
        Err(e) => {
            println!("  [WARN]  {:28} list failed: {e}", spec.name);
            return (spec.name.to_string(), spec.epochs, Vec::new());
        }
    };

    let dst = cache_dir.join(spec.output_file);
    let tmp = cache_dir.join(format!("{}.tmp", spec.output_file));
    let Ok(f) = File::create(&tmp) else {
        println!("  [WARN]  {:28} cannot create tmp file {}", spec.name, tmp.display());
        return (spec.name.to_string(), spec.epochs, Vec::new());
    };
    let mut writer = BufWriter::with_capacity(512 * 1024, f);
    let mut seen = FxHashSet::default();
    let mut convs = Vec::new();

    for (rpath, url) in &urls {
        if convs.len() >= spec.max_rows {
            break;
        }
        match download_bytes(client, token, url) {
            Ok(data) => {
                if let Err(e) =
                    process_downloaded_file(rpath, data, spec, re, &mut seen, &mut convs, &mut writer)
                {
                    println!("  [WARN]  {:28} parse error on {rpath}: {e}", spec.name);
                }
            }
            Err(e) => {
                println!("  [WARN]  {:28} download failed on {rpath}: {e}", spec.name);
                if e.to_string().contains("HTTP 401") || e.to_string().contains("HTTP 403") {
                    break;
                }
            }
        }
    }

    let _ = writer.flush();
    drop(writer);
    if !convs.is_empty() {
        if let Err(e) = fs::rename(&tmp, &dst) {
            // Fallback copy across filesystems (e.g., if Drive FUSE rejects rename)
            let _ = fs::copy(&tmp, &dst);
            let _ = fs::remove_file(&tmp);
            let _ = e;
        }
        println!(
            "  [DONE]  {:28} {:7} convs ({:.1}s, {} files)",
            spec.name,
            convs.len(),
            t0.elapsed().as_secs_f64(),
            urls.len()
        );
    } else {
        let _ = fs::remove_file(&tmp);
        println!("  [EMPTY] {:28} 0 convs ({:.1}s)", spec.name, t0.elapsed().as_secs_f64());
    }
    (spec.name.to_string(), spec.epochs, convs)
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
// Pattern C Binary Shard Writer (dtype_bytes = 4)
// =============================================================================

fn write_pretok_shard(
    out_dir: &Path,
    stem: &str,
    docs: &[&Vec<u32>],
    bos_token_id: u32,
    vocab_size: u32,
) -> Result<(u64, u64)> {
    let bin_path = out_dir.join(format!("{stem}.tok.bin"));
    let idx_path = out_dir.join(format!("{stem}.tok.idx"));

    let mut bin_writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&bin_path)?);
    bin_writer.write_all(&[0u8; HEADER_LEN])?;

    let mut offsets: Vec<u64> = Vec::with_capacity(docs.len() + 1);
    offsets.push(0);
    let mut total_tokens = 0u64;
    for doc in docs {
        for &tok in *doc {
            bin_writer.write_all(&tok.to_le_bytes())?;
        }
        total_tokens += doc.len() as u64;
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
    idx_hdr[16..24].copy_from_slice(&(docs.len() as u64).to_le_bytes());
    idx_hdr[24..32].copy_from_slice(&total_tokens.to_le_bytes());
    idx_writer.write_all(&idx_hdr)?;
    for off in &offsets {
        idx_writer.write_all(&off.to_le_bytes())?;
    }
    idx_writer.flush()?;

    Ok((docs.len() as u64, total_tokens))
}

// =============================================================================
// Main Entrypoint
// =============================================================================

fn main() -> Result<()> {
    let args = Args::parse();
    let t_start = Instant::now();
    fs::create_dir_all(&args.cache_dir)?;
    fs::create_dir_all(&args.output_dir)?;

    let token = load_hf_token();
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
        .pool_max_idle_per_host(16)
        .user_agent("mesosfer-fast-sft-prepare/0.1")
        .build()?;

    let re = Arc::new(ConvertersRegex::new());
    let repo_sft_dir = args.repo_dir.join("data").join("sft");

    // 1. Parallel download/load of all external HF sources
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers.max(1))
        .build()?;
    let done_counter = AtomicUsize::new(0);
    let total_ext = selected_specs.len();
    let external_results: Vec<(String, usize, Vec<Vec<Message>>)> = pool.install(|| {
        selected_specs
            .par_iter()
            .map(|spec| {
                let res = fetch_or_load_external_source(
                    &client,
                    token.as_deref(),
                    spec,
                    &repo_sft_dir,
                    &args.cache_dir,
                    &re,
                );
                let d = done_counter.fetch_add(1, Ordering::Relaxed) + 1;
                println!("[FAST_SFT] External progress: {d}/{total_ext} sources completed");
                res
            })
            .collect()
    });

    // 2. Load local curated repo SFT JSONLs with exact epoch multipliers
    let mut local_specs: Vec<(&str, usize)> = vec![
        ("identity_conversations.jsonl", 2),
        ("identity_conversations_en.jsonl", 2),
        ("rules.jsonl", 4),
        ("instruction_following_conversations_en.jsonl", 4),
        ("cyber_defensive_conversations.jsonl", 1),
        ("cyber_defensive_conversations_en.jsonl", 1),
        ("cloud_security_sft.jsonl", 2),
        ("cloud_security_sft_en.jsonl", 2),
        ("tool_oriented_cyber_sft.jsonl", 1),
        ("tool_calling_conversations_en.jsonl", 4),
        ("gemini_teacher_conversations.jsonl", 4),
        ("agentic_coding_sft.jsonl", 2),
        ("real_agentic_tool_calling_sft.jsonl", 2),
        ("offensive_agentic_lab_sft.jsonl", 1),
    ];
    if args.include_alpaca_id {
        local_specs.push(("alpaca_indonesian_sft.jsonl", 1));
    }

    let mut train_groups: Vec<(String, usize, Vec<Vec<Message>>)> = Vec::new();
    for (fname, epochs) in local_specs {
        let p = repo_sft_dir.join(fname);
        if p.is_file() {
            if let Ok(convs) = load_jsonl_conversations(&p, &re) {
                if !convs.is_empty() {
                    println!("  [LOCAL] {:44} {:7} convs x{}", fname, convs.len(), epochs);
                    train_groups.push((fname.to_string(), epochs, convs));
                }
            }
        }
    }
    for (name, epochs, convs) in external_results {
        if !convs.is_empty() {
            train_groups.push((name, epochs, convs));
        }
    }

    // 3. Load held-out validation conversations (never in train!)
    let mut val_convs: Vec<Vec<Message>> = Vec::new();
    for vname in [
        "mesosfer_validation_conversations.jsonl",
        "mesosfer_validation_conversations_en.jsonl",
    ] {
        let p = repo_sft_dir.join(vname);
        if p.is_file() {
            if let Ok(mut cs) = load_jsonl_conversations(&p, &re) {
                println!("  [VAL]   {:44} {:7} convs", vname, cs.len());
                val_convs.append(&mut cs);
            }
        }
    }

    // 4. Multi-core Rayon BPE render_conversation + mask bit encoding
    let t_tok = Instant::now();
    let mut rendered_train: Vec<Vec<u32>> = Vec::new();
    let mut total_dropped = 0usize;
    for (name, epochs, convs) in train_groups {
        let raw_len = convs.len();
        let encoded: Vec<Vec<u32>> = convs
            .par_iter()
            .filter_map(|m| tok.render_conversation_packed(m, args.max_seq_len))
            .collect();
        total_dropped += raw_len.saturating_sub(encoded.len());
        for _ in 0..epochs {
            rendered_train.extend(encoded.iter().cloned());
        }
        let _ = name;
    }

    let mut rendered_val: Vec<Vec<u32>> = val_convs
        .par_iter()
        .filter_map(|m| tok.render_conversation_packed(m, args.max_seq_len))
        .collect();

    // Deterministic shuffle of train mixture
    let mut rng = StdRng::seed_from_u64(42);
    rendered_train.shuffle(&mut rng);

    if rendered_val.is_empty() && rendered_train.len() > 20 {
        let take = (rendered_train.len() / 100).clamp(16, 512);
        rendered_val = rendered_train.split_off(rendered_train.len() - take);
        println!("[FAST_SFT] No local val jsonl found; carved {} holdout convs", rendered_val.len());
    }

    if rendered_train.is_empty() {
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

    // 5. Write strided train_sft_XX + val_sft_00 binary shards
    let n_shards = args.train_shards.max(1).min(rendered_train.len());
    let mut total_train_tokens = 0u64;
    let mut total_sup_tokens = 0u64;
    for s in 0..n_shards {
        let slice_refs: Vec<&Vec<u32>> = rendered_train
            .iter()
            .skip(s)
            .step_by(n_shards)
            .collect();
        for doc in &slice_refs {
            total_sup_tokens += doc.iter().filter(|&&t| (t & SFT_UNSUP_BIT) == 0).count() as u64;
        }
        let (_, toks) = write_pretok_shard(
            &args.output_dir,
            &format!("train_sft_{s:02}"),
            &slice_refs,
            tok.bos,
            tok.vocab_size,
        )?;
        total_train_tokens += toks;
    }

    let val_refs: Vec<&Vec<u32>> = rendered_val.iter().collect();
    let (val_docs, val_tokens) = write_pretok_shard(
        &args.output_dir,
        "val_sft_00",
        &val_refs,
        tok.bos,
        tok.vocab_size,
    )?;

    println!(
        "[FAST_SFT] COMPLETE in {:.1}s (tokenize+write {:.1}s) | train={} convs ({} tok, {:.1}% supervised, {} shards) | val={} convs ({} tok) | dropped_overlen={}",
        t_start.elapsed().as_secs_f64(),
        t_tok.elapsed().as_secs_f64(),
        rendered_train.len(),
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
    use arrow_array::builder::{ListBuilder, StringBuilder, StructBuilder};
    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use parquet::arrow::ArrowWriter;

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
}
