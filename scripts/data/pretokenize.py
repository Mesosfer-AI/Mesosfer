"""
Offline Stage 1 Pre-Tokenizer CLI wrapper for Mesosfer Pattern C (.tok.bin + .tok.idx).

Exports the active Mesosfer tokenizer (including 96K u32 vocab) into the NCTK binary
format and invokes the compiled Rust `pretokenize` binary across selected Parquet shards.

Example:
    python -m scripts.data.pretokenize --output-dir /content/mesosfer_research/pretok_96k --max-shards 7 --include-val
"""

import argparse
import os
import subprocess
import sys

from mesosfer.data.dataloader import _serialize_tokenizer_for_rust
from mesosfer.data.dataset import list_parquet_files, split_parquet_paths
from mesosfer.data.tokenizer import RustBPETokenizer, get_tokenizer


def _pretokenize_binary_path() -> str:
    exe = "pretokenize.exe" if sys.platform == "win32" else "pretokenize"
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "tools", "fast_dataloader", "target", "release", exe)


def pretokenize_directory(
    input_dir,
    output_dir,
    tokenizer=None,
    threads=None,
    max_shards=-1,
    include_val=True,
    keep_blob=False,
):
    """Export `tokenizer` as NCTK and pre-tokenize selected Parquet shards into Pattern C format."""
    bin_path = _pretokenize_binary_path()
    if not os.path.exists(bin_path):
        raise FileNotFoundError(
            f"Compiled Rust pretokenize binary not found at {bin_path}. "
            "Build it with: cargo build --release (inside tools/fast_dataloader/)"
        )

    tok = tokenizer if tokenizer is not None else get_tokenizer()
    n_threads = threads if threads is not None else (os.cpu_count() or 2)
    os.makedirs(output_dir, exist_ok=True)
    blob_path = os.path.join(output_dir, "tokenizer.nctk.bin")
    list_path = os.path.join(output_dir, "_shards.txt")

    data_dir = input_dir if input_dir else None
    all_paths = list_parquet_files(data_dir=data_dir)
    if not all_paths:
        raise FileNotFoundError(f"No parquet shards found (data_dir={data_dir!r})")

    if max_shards is not None and max_shards > 0:
        train_paths = split_parquet_paths(all_paths, "train")[:max_shards]
        val_paths = split_parquet_paths(all_paths, "val") if include_val else []
        selected = train_paths + [p for p in val_paths if p not in train_paths]
    else:
        selected = all_paths

    with open(blob_path, "wb") as f:
        f.write(_serialize_tokenizer_for_rust(tok))
    with open(list_path, "w", encoding="utf-8") as f:
        for p in selected:
            f.write(os.path.abspath(p) + "\n")

    try:
        subprocess.run(
            [
                bin_path,
                "--file-list", list_path,
                "--output-dir", os.path.abspath(output_dir),
                "--tok-blob", blob_path,
                "--threads", str(n_threads),
            ],
            check=True,
        )
    finally:
        if os.path.exists(list_path):
            os.remove(list_path)
        if not keep_blob and os.path.exists(blob_path):
            os.remove(blob_path)


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize Parquet shards into Mesosfer Pattern C format")
    parser.add_argument("--input-dir", type=str, default="", help="single parquet dir (empty = merge default DATA_DIR + AUXILIARY_DATA_DIRS)")
    parser.add_argument("--output-dir", type=str, required=True, help="output directory for .tok.bin/.tok.idx shards")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="directory containing tokenizer.pkl (default: active Mesosfer tokenizer)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2, help="Rust Rayon worker threads")
    parser.add_argument("--max-shards", type=int, default=-1, help="optional cap on number of shuffled train shards (-1 = all)")
    parser.add_argument("--include-val", action=argparse.BooleanOptionalAction, default=True, help="include validation shard(s) when --max-shards is set")
    parser.add_argument("--keep-blob", action="store_true", help="keep intermediate tokenizer.nctk.bin inside output-dir")
    args = parser.parse_args()

    tok = RustBPETokenizer.from_directory(args.tokenizer_dir) if args.tokenizer_dir else get_tokenizer()
    pretokenize_directory(
        input_dir=args.input_dir or None,
        output_dir=args.output_dir,
        tokenizer=tok,
        threads=args.threads,
        max_shards=args.max_shards,
        include_val=args.include_val,
        keep_blob=args.keep_blob,
    )


if __name__ == "__main__":
    main()
