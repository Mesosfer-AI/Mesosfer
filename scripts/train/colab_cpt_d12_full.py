import gc, glob, json, os, pickle, re, shutil, struct, subprocess, sys, time
from datetime import datetime, timezone
from IPython.display import clear_output
from google.colab import drive

# Bebaskan VRAM jika cell evaluasi sebelumnya masih menyimpan model di kernel ini
if "torch" in sys.modules:
    for _v in ("model", "engine", "base_model", "base_engine"):
        if _v in globals():
            del globals()[_v]
    gc.collect()
    try:
        sys.modules["torch"].cuda.empty_cache()
    except Exception:
        pass

def run_stream(cmd, cwd=None, env=None):
    printable = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"$ {printable}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        shell=isinstance(cmd, str),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = []
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {printable}\n--- Last output ---\n{''.join(tail)}")

# 0. Load HF_TOKEN dari Colab Secrets / env (wajib untuk Primus-* & the-stack-dedup)
try:
    from google.colab import userdata
    _hf_tok = (userdata.get("HF_TOKEN") or "").strip()
    if _hf_tok and _hf_tok != "your_hugging_face_token_here":
        os.environ["HF_TOKEN"] = _hf_tok
except Exception:
    pass
print(f"[AUTH] HF_TOKEN={'present (gated datasets aktif)' if os.environ.get('HF_TOKEN') else 'KOSONG (set HF_TOKEN di Colab Secrets!)'}", flush=True)

if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

REPO_DIR = "/content/mesosfer"
BASE_DIR = "/content/mesosfer_base"
WORK_DIR = "/content/mesosfer_research"
DRV_ROOT = "/content/drive/MyDrive/mesosfer"

# KEBIJAKAN ZERO-DELETE DI DRIVE (5 TB): semua model lama & semua checkpoint baru disimpan permanen di Drive!
CPT_TAG = "chinchilla_12b_clean_d12"
DRV_BASE_3B_STEP = f"{DRV_ROOT}/base_checkpoints/chinchilla_3b_v3_fp8/step_046080"
DRV_PRETOK_3B = f"{DRV_ROOT}/pretok_chinchilla_3b"
DRV_PARQUET_14B = f"{DRV_ROOT}/base_data_cybersecurity"
DRV_BOOST_PQ = f"{DRV_ROOT}/base_data_cpt_boost"
DRV_UNSEEN_FALLBACK_PQ = f"{DRV_ROOT}/base_data_cpt_unseen"

LOC_BOOST_PQ = f"{WORK_DIR}/cpt_boost_parquet"
LOC_PRETOK_CPT = f"{WORK_DIR}/pretok_cpt_d12_full"
DRV_PRETOK_CPT = f"{DRV_ROOT}/pretok_cpt_d12_full"

LOC_CPT_CKPT = f"{WORK_DIR}/ckpt_clean_d12"
DRV_CPT_CKPT = f"{DRV_ROOT}/base_checkpoints/{CPT_TAG}"
LOC_PT_EXPORT = f"{BASE_DIR}/base_pt_checkpoints/{CPT_TAG}"
DRV_PT_EXPORT = f"{DRV_ROOT}/base_pt_checkpoints/{CPT_TAG}"

CPT_LOG = f"{WORK_DIR}/rust_clean_d12.log"
CPT_PLAN_DRV = f"{DRV_CPT_CKPT}/_CLEAN_PLAN.json"

assert os.path.isfile(f"{DRV_BASE_3B_STEP}/weights.bin"), f"Missing {DRV_BASE_3B_STEP}/weights.bin!"
assert os.path.isfile(f"{DRV_BASE_3B_STEP}/optim.bin"), f"Missing {DRV_BASE_3B_STEP}/optim.bin!"
assert os.path.isfile(f"{DRV_ROOT}/tokenizer/tokenizer.pkl"), "Missing tokenizer.pkl on Drive!"

def snapshot_base_3b():
    return {
        p: (os.stat(p).st_size, os.stat(p).st_mtime_ns)
        for p in (f"{DRV_BASE_3B_STEP}/weights.bin", f"{DRV_BASE_3B_STEP}/optim.bin")
    }

BASE_3B_SNAPSHOT = snapshot_base_3b()
print("[GUARD] Base 3B step_046080 read-only snapshot captured (zero-delete 5TB Drive policy active).", flush=True)

for d in (
    WORK_DIR, BASE_DIR, LOC_BOOST_PQ, LOC_PRETOK_CPT, LOC_CPT_CKPT, LOC_PT_EXPORT,
    DRV_BOOST_PQ, DRV_PRETOK_CPT, DRV_CPT_CKPT, DRV_PT_EXPORT,
):
    os.makedirs(d, exist_ok=True)
os.environ["MESOSFER_BASE_DIR"] = BASE_DIR
os.environ["mesosfer_BASE_DIR"] = BASE_DIR

free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
drv_free_gb = shutil.disk_usage("/content/drive/MyDrive").free / (1024 ** 3)
gpu_info = subprocess.getoutput("nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader").strip()
print(f"[SYS] GPU: {gpu_info} | Local /content free: {free_gb:.1f} GB | Drive free: {drv_free_gb:.1f} GB", flush=True)
assert "L4" in gpu_info, f"Switch runtime ke NVIDIA L4 dulu! Terdeteksi: {gpu_info}"

def verify_tok_pair(bin_path: str, idx_path: str) -> tuple:
    if not (os.path.isfile(bin_path) and os.path.isfile(idx_path)):
        return False, 0, 0
    if os.path.getsize(bin_path) < 32 or os.path.getsize(idx_path) < 40:
        return False, 0, 0
    try:
        with open(bin_path, "rb") as fb:
            bh = fb.read(32)
        with open(idx_path, "rb") as fi:
            ih = fi.read(32)
        if bh[:8] != b"NCTOKBIN" or ih[:8] != b"NCTOKIDX":
            return False, 0, 0
        vb, dtype_b, _bos, _voc, tot_b = struct.unpack("<IIIIQ", bh[8:32])
        vi, _res, num_docs, tot_i = struct.unpack("<IIQQ", ih[8:32])
        if vb != 1 or vi != 1 or dtype_b not in (2, 4) or tot_b != tot_i or num_docs == 0:
            return False, 0, 0
        if os.path.getsize(bin_path) != 32 + tot_b * dtype_b:
            return False, 0, 0
        if os.path.getsize(idx_path) != 32 + (num_docs + 1) * 8:
            return False, 0, 0
        return True, int(num_docs), int(tot_b)
    except Exception:
        return False, 0, 0

TARGET_PLAN_VERSION = 2
TARGET_WEIGHT_DECAY = 0.08
TARGET_WARMDOWN_RATIO = 0.88

already_running = bool(subprocess.getoutput("pgrep -f '[r]un_rust_clean_d12_bg.py|[m]esosfer_train.*ckpt_clean_d12'").strip())
needs_schedule_upgrade = False
if os.path.isfile(CPT_PLAN_DRV):
    try:
        _cur_plan = json.load(open(CPT_PLAN_DRV, "r", encoding="utf-8"))
        if int(_cur_plan.get("plan_version", 1)) < TARGET_PLAN_VERSION:
            needs_schedule_upgrade = True
    except Exception:
        pass

if needs_schedule_upgrade and already_running:
    print(
        f"[SCHEDULE UPGRADE v{TARGET_PLAN_VERSION}] Detected legacy v1 plan (wd=0.28, warmdown=0.50). "
        f"Upgrading to wd={TARGET_WEIGHT_DECAY}, warmdown={TARGET_WARMDOWN_RATIO} with zero-loss --resume...",
        flush=True,
    )
    if os.path.isfile(CPT_LOG):
        _log_txt = open(CPT_LOG, "r", encoding="utf-8", errors="replace").read()
        _m_steps = re.findall(r"step\s+(\d+)/\d+", _log_txt)
        if _m_steps:
            _cur_st = int(_m_steps[-1])
            if (_cur_st % 1000) >= 800:
                _next_ckpt = ((_cur_st // 1000) + 1) * 1000
                _target_sync = f"[DRIVE] Synced step_{_next_ckpt:06d}"
                print(
                    f"[SCHEDULE UPGRADE] At step {_cur_st} (close to step_{_next_ckpt:06d}); "
                    f"waiting up to 12m for Drive sync before restarting...",
                    flush=True,
                )
                _t_wait = time.time()
                while time.time() - _t_wait < 720:
                    _lt = open(CPT_LOG, "r", encoding="utf-8", errors="replace").read()
                    if _target_sync in _lt:
                        print(f"[SCHEDULE UPGRADE] Confirmed {_target_sync}!", flush=True)
                        break
                    if not subprocess.getoutput("pgrep -f '[m]esosfer_train.*ckpt_clean_d12'").strip():
                        break
                    time.sleep(5)
    subprocess.run(["pkill", "-f", "[r]un_rust_clean_d12_bg.py"], check=False)
    subprocess.run(["pkill", "-f", "[m]esosfer_train.*ckpt_clean_d12"], check=False)
    time.sleep(3)
    already_running = False

if not already_running:
    # Hentikan proses CPT lama (mismatch tokenizer step_046080) jika masih berjalan agar VRAM L4 bersih
    if subprocess.getoutput("pgrep -f '[r]un_rust_cpt_bg.py|[m]esosfer_train.*ckpt_cpt_d12'").strip():
        print("[SWITCH] Menghentikan proses CPT lama (mismatch tokenizer step_046080) & membebaskan VRAM L4...", flush=True)
        subprocess.run(["pkill", "-f", "[r]un_rust_cpt_bg.py"], check=False)
        subprocess.run(["pkill", "-f", "[m]esosfer_train.*ckpt_cpt_d12"], check=False)
        time.sleep(3)
    # Bersihkan sisa proses pretokenize / scratch lokal (aman, TIDAK pernah menyentuh Google Drive)
    subprocess.run(["pkill", "-f", "[p]retokenize|[s]ync_pretok_bg.py"], check=False)
    if os.path.isdir("/dev/shm/mesosfer_pq_stage"):
        shutil.rmtree("/dev/shm/mesosfer_pq_stage", ignore_errors=True)
    if os.path.isdir(f"{WORK_DIR}/ckpt_init_base_3b_ro"):
        shutil.rmtree(f"{WORK_DIR}/ckpt_init_base_3b_ro", ignore_errors=True)

    # 1. Sync repo experiment/nvidia-l4
    if not os.path.isdir(f"{REPO_DIR}/.git"):
        run_stream(["git", "clone", "--depth", "1", "-b", "experiment/nvidia-l4",
                    "https://github.com/Mesosfer-AI/Mesosfer.git", REPO_DIR])
    else:
        run_stream(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin",
                    "+refs/heads/experiment/nvidia-l4:refs/remotes/origin/experiment/nvidia-l4"])
        run_stream(["git", "-C", REPO_DIR, "checkout", "-B", "experiment/nvidia-l4", "FETCH_HEAD"])

    git_sha = subprocess.check_output(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], text=True).strip()
    m_cu = re.search(r"release\s+(\d+\.\d+)", subprocess.getoutput("nvcc --version"))
    cuda_ver = m_cu.group(1).replace(".", "") if m_cu else "unk"
    BIN_CACHE = f"{DRV_ROOT}/bin/sm89_{git_sha}_cu{cuda_ver}"
    os.makedirs(BIN_CACHE, exist_ok=True)
    print(f"[REPO] HEAD={git_sha} | CUDA={cuda_ver} | BIN_CACHE={BIN_CACHE}", flush=True)

    # 2. Build/restore 3 Rust binaries: fast_prepare, pretokenize, mesosfer_train
    cargo_bin = os.path.expanduser("~/.cargo/bin/cargo")
    if not os.path.isfile(cargo_bin) and shutil.which("cargo") is None:
        run_stream("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    env_build = os.environ.copy()
    env_build["PATH"] = f"{os.path.expanduser('~/.cargo/bin')}:{env_build.get('PATH', '')}"

    BIN_FAST_PREP = f"{WORK_DIR}/fast_prepare"
    BIN_PRETOK = f"{WORK_DIR}/pretokenize"
    BIN_TRAIN = f"{WORK_DIR}/mesosfer_train"

    def ensure_binary(local_bin: str, cached_candidates: list, manifest_rel: str, bin_name: str, run_tests: bool = False):
        for cand in cached_candidates:
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                shutil.copy2(cand, local_bin)
                os.chmod(local_bin, 0o755)
                if subprocess.run([local_bin, "--help"], capture_output=True).returncode in (0, 1, 2):
                    print(f"[BIN] Restored verified {bin_name} from {cand}", flush=True)
                    return
        print(f"[BUILD] Compiling {bin_name} (--release)...", flush=True)
        run_stream(["cargo", "build", "--release", "--manifest-path", f"{REPO_DIR}/{manifest_rel}", "--bin", bin_name], env=env_build)
        if run_tests:
            run_stream(["cargo", "test", "--release", "--manifest-path", f"{REPO_DIR}/{manifest_rel}", "--bin", bin_name], env=env_build)
        built = f"{REPO_DIR}/{os.path.dirname(manifest_rel)}/target/release/{bin_name}"
        shutil.copy2(built, local_bin)
        os.chmod(local_bin, 0o755)
        tmp_c = f"{cached_candidates[0]}.tmp"
        shutil.copy2(local_bin, tmp_c)
        os.replace(tmp_c, cached_candidates[0])
        print(f"[BUILD] Cached {bin_name} -> {cached_candidates[0]}", flush=True)

    ensure_binary(
        BIN_FAST_PREP,
        [
            f"{BIN_CACHE}/fast_prepare",
            f"{DRV_ROOT}/bin/sm89_1fdd6b4_cu{cuda_ver}/fast_prepare",
            f"{DRV_ROOT}/bin/sm89_e2e3294_cu{cuda_ver}/fast_prepare",
            f"{DRV_ROOT}/bin/sm89_8728998_cu{cuda_ver}/fast_prepare",
        ],
        "tools/fast_prepare/Cargo.toml",
        "fast_prepare",
        run_tests=True,
    )
    ensure_binary(
        BIN_PRETOK,
        [
            f"{BIN_CACHE}/pretokenize",
            f"{DRV_ROOT}/bin/sm89_1fdd6b4_cu{cuda_ver}/pretokenize",
            f"{DRV_ROOT}/bin/sm89_e2e3294_cu{cuda_ver}/pretokenize",
            f"{DRV_ROOT}/bin/sm89_8728998_cu{cuda_ver}/pretokenize",
        ],
        "tools/fast_dataloader/Cargo.toml",
        "pretokenize",
        run_tests=False,
    )
    ensure_binary(
        BIN_TRAIN,
        [
            f"{BIN_CACHE}/mesosfer_train",
            f"{DRV_ROOT}/bin/sm89_1fdd6b4_cu{cuda_ver}/mesosfer_train",
            f"{DRV_ROOT}/bin/sm89_e2e3294_cu{cuda_ver}/mesosfer_train",
            f"{DRV_ROOT}/bin/sm89_8728998_cu{cuda_ver}/mesosfer_train",
            f"{DRV_ROOT}/bin/sm89_b3c970a_cu{cuda_ver}/mesosfer_train",
            f"{DRV_ROOT}/bin/sm89_2265ae7_cu{cuda_ver}/mesosfer_train",
        ],
        "tools/rust_trainer/Cargo.toml",
        "mesosfer_train",
        run_tests=False,
    )

    # 3. Export NCTK_BLOB & TOK_BYTES_BIN atomically
    run_stream([sys.executable, "-m", "pip", "install", "-q", "tiktoken"])
    loc_tok_dir = f"{BASE_DIR}/tokenizer"
    os.makedirs(loc_tok_dir, exist_ok=True)
    for fn in ("tokenizer.pkl", "token_bytes.pt"):
        dst = f"{loc_tok_dir}/{fn}"
        if not (os.path.isfile(dst) and os.path.getsize(dst) > 0):
            shutil.copy2(f"{DRV_ROOT}/tokenizer/{fn}", dst)

    NCTK_BLOB = f"{WORK_DIR}/tokenizer.nctk"
    TOK_BYTES_BIN = f"{WORK_DIR}/token_bytes.bin"
    export_code = f"""
import os, pickle, struct, torch
enc = pickle.load(open("{loc_tok_dir}/tokenizer.pkl", "rb"))
pat = enc._pat_str.encode("utf-8")
ranks = enc._mergeable_ranks
specials = enc._special_tokens
bos_id = specials["<|bos|>"]
with open("{NCTK_BLOB}.tmp", "wb") as f:
    f.write(b"NCTK")
    f.write(struct.pack("<II", bos_id, len(pat)))
    f.write(pat)
    f.write(struct.pack("<I", len(ranks)))
    for k, v in ranks.items():
        f.write(struct.pack("<I", len(k)))
        f.write(k)
        f.write(struct.pack("<I", v))
    f.write(struct.pack("<I", len(specials)))
    for k, v in specials.items():
        kb = k.encode("utf-8")
        f.write(struct.pack("<I", len(kb)))
        f.write(kb)
        f.write(struct.pack("<I", v))
os.replace("{NCTK_BLOB}.tmp", "{NCTK_BLOB}")
tb = torch.load("{loc_tok_dir}/token_bytes.pt", map_location="cpu").to(torch.int32).contiguous()
open("{TOK_BYTES_BIN}.tmp", "wb").write(tb.numpy().tobytes())
os.replace("{TOK_BYTES_BIN}.tmp", "{TOK_BYTES_BIN}")
print(f"BOS_ID={{bos_id}} VOCAB={{len(ranks)+len(specials)}} TB_LEN={{tb.numel()}}")
"""
    tok_info = subprocess.check_output([sys.executable, "-c", export_code], text=True).strip()
    print("[TOK]", tok_info, flush=True)
    bos_id = int(re.search(r"BOS_ID=(\d+)", tok_info).group(1))
    vocab_real = int(re.search(r"VOCAB=(\d+)", tok_info).group(1))

    # 4. Pastikan 2.0B CPT Boost Parquets (35% ID + 35% Cybersec + 25% Python/Clean Code + 5% Math, reverse queue disjoint) siap di Drive
    boost_done_marker = f"{DRV_BOOST_PQ}/_BOOST_DONE.json"
    if not os.path.isfile(boost_done_marker):
        print("[CPT BOOST] Downloading + building ~2.0B disjoint Indonesian + Cybersec + Python/Code shards...", flush=True)
        run_stream([
            BIN_FAST_PREP,
            "--cpt-boost",
            "--max-tokens", "2000000000",
            "--output-dir", LOC_BOOST_PQ,
            "--repo-dir", REPO_DIR,
            "--workers", "16",
            "--writer-threads", "4",
        ])
        boost_pqs = sorted(glob.glob(f"{LOC_BOOST_PQ}/cpt_boost_*.parquet"))
        assert boost_pqs, "fast_prepare --cpt-boost produced 0 parquet shards!"
        print(f"[CPT BOOST] Syncing {len(boost_pqs)} boost parquets to {DRV_BOOST_PQ}...", flush=True)
        for fp in boost_pqs:
            bn = os.path.basename(fp)
            tmp_d = f"{DRV_BOOST_PQ}/{bn}.tmp"
            subprocess.run(["timeout", "180", "cp", "-f", fp, tmp_d], check=True)
            os.replace(tmp_d, f"{DRV_BOOST_PQ}/{bn}")
        tmp_m = f"{boost_done_marker}.tmp"
        json.dump({"created_at": datetime.now(timezone.utc).isoformat(), "shards": [os.path.basename(p) for p in boost_pqs]}, open(tmp_m, "w"), indent=2)
        os.replace(tmp_m, boost_done_marker)
        os.sync()
    boost_pqs_drv = sorted(glob.glob(f"{DRV_BOOST_PQ}/cpt_boost_*.parquet"))
    print(f"[CPT BOOST] Ready: {len(boost_pqs_drv)} boost parquets on Drive.", flush=True)

    # 5. Kumpulkan SEMUA shard belum terpakai dari base_data_cybersecurity (~172 shards = ~10.9B unseen tokens!)
    seen_stems = {
        os.path.basename(p).replace(".tok.bin", "")
        for p in glob.glob(f"{DRV_PRETOK_3B}/*.tok.bin")
        if not os.path.basename(p).startswith("val_")
    }
    unseen_base_pqs = sorted(
        p for p in glob.glob(f"{DRV_PARQUET_14B}/*.parquet")
        if not os.path.basename(p).startswith("val_")
        and os.path.splitext(os.path.basename(p))[0] not in seen_stems
    )
    if not unseen_base_pqs:
        # Fallback jika folder base_data_cybersecurity tidak tersedia di Drive
        os.makedirs(DRV_UNSEEN_FALLBACK_PQ, exist_ok=True)
        fb_marker = f"{DRV_UNSEEN_FALLBACK_PQ}/_DONE.json"
        if not os.path.isfile(fb_marker):
            loc_fb = f"{WORK_DIR}/cpt_unseen_fallback_pq"
            os.makedirs(loc_fb, exist_ok=True)
            print("[CPT FALLBACK] base_data_cybersecurity tidak ditemukan; membuat ~10.9B shard baru ke Drive...", flush=True)
            run_stream([
                BIN_FAST_PREP,
                "--max-tokens", "10900000000",
                "--shard-prefix", "cpt_base",
                "--val-ratio", "0.0",
                "--output-dir", loc_fb,
                "--repo-dir", REPO_DIR,
                "--workers", "16",
                "--writer-threads", "4",
            ])
            for fp in sorted(glob.glob(f"{loc_fb}/cpt_base_*.parquet")):
                bn = os.path.basename(fp)
                subprocess.run(["timeout", "180", "cp", "-f", fp, f"{DRV_UNSEEN_FALLBACK_PQ}/{bn}.tmp"], check=True)
                os.replace(f"{DRV_UNSEEN_FALLBACK_PQ}/{bn}.tmp", f"{DRV_UNSEEN_FALLBACK_PQ}/{bn}")
            json.dump({"created_at": datetime.now(timezone.utc).isoformat()}, open(f"{fb_marker}.tmp", "w"))
            os.replace(f"{fb_marker}.tmp", fb_marker)
            os.sync()
        unseen_base_pqs = sorted(glob.glob(f"{DRV_UNSEEN_FALLBACK_PQ}/cpt_base_*.parquet"))

    all_cpt_pqs = unseen_base_pqs + boost_pqs_drv
    print(f"[CPT CORPUS] Unseen base shards={len(unseen_base_pqs)} + Boost shards={len(boost_pqs_drv)} => Total={len(all_cpt_pqs)} parquets (excluded {len(seen_stems)} seen 3B shards).", flush=True)
    assert len(all_cpt_pqs) > 0, "No CPT parquets found!"

    # 6. Resumable Pretokenization — lanjut otomatis dari shard terakhir yang sudah valid (batch 16 parquet sekuensial stabil)
    to_pretok = []
    restored_cnt = 0
    local_ready_cnt = 0
    for pq in all_cpt_pqs:
        stem = os.path.splitext(os.path.basename(pq))[0]
        loc_b, loc_i = f"{LOC_PRETOK_CPT}/{stem}.tok.bin", f"{LOC_PRETOK_CPT}/{stem}.tok.idx"
        drv_b, drv_i = f"{DRV_PRETOK_CPT}/{stem}.tok.bin", f"{DRV_PRETOK_CPT}/{stem}.tok.idx"
        ok_loc, _, _ = verify_tok_pair(loc_b, loc_i)
        if ok_loc:
            local_ready_cnt += 1
            if not verify_tok_pair(drv_b, drv_i)[0]:
                subprocess.run(["timeout", "180", "cp", "-f", loc_b, f"{drv_b}.tmp"], check=True)
                os.replace(f"{drv_b}.tmp", drv_b)
                subprocess.run(["timeout", "180", "cp", "-f", loc_i, f"{drv_i}.tmp"], check=True)
                os.replace(f"{drv_i}.tmp", drv_i)
            continue
        ok_drv, _, _ = verify_tok_pair(drv_b, drv_i)
        if ok_drv:
            subprocess.run(["timeout", "180", "cp", "-f", drv_b, f"{loc_b}.tmp"], check=True)
            os.replace(f"{loc_b}.tmp", loc_b)
            subprocess.run(["timeout", "180", "cp", "-f", drv_i, f"{loc_i}.tmp"], check=True)
            os.replace(f"{loc_i}.tmp", loc_i)
            restored_cnt += 1
            if restored_cnt % 25 == 0 or restored_cnt == len(all_cpt_pqs):
                print(f"[PRETOK] Restored {restored_cnt}/{len(all_cpt_pqs)} verified shards from Drive -> local NVMe...", flush=True)
            continue
        to_pretok.append(pq)

    already_done = local_ready_cnt + restored_cnt
    print(f"[PRETOK] Continue status: sudah selesai={already_done}/{len(all_cpt_pqs)} shard (local={local_ready_cnt}, drive_restored={restored_cnt}) | sisa={len(to_pretok)} shard", flush=True)
    if to_pretok:
        batch_sz = 16
        n_batches = (len(to_pretok) + batch_sz - 1) // batch_sz
        for bi in range(0, len(to_pretok), batch_sz):
            batch = to_pretok[bi:bi + batch_sz]
            flist = f"{WORK_DIR}/pretok_batch_list.txt"
            with open(flist, "w", encoding="utf-8") as f:
                for p in batch:
                    f.write(p + "\n")
            done_so_far = already_done + bi
            print(f"[PRETOK] Batch lanjut {bi//batch_sz + 1}/{n_batches} ({len(batch)} parquets | total shard {done_so_far}->{done_so_far + len(batch)}/{len(all_cpt_pqs)})...", flush=True)
            run_stream([
                BIN_PRETOK,
                "--file-list", flist,
                "--output-dir", LOC_PRETOK_CPT,
                "--tok-blob", NCTK_BLOB,
                "--threads", "4",
            ])
            for p in batch:
                stem = os.path.splitext(os.path.basename(p))[0]
                loc_b, loc_i = f"{LOC_PRETOK_CPT}/{stem}.tok.bin", f"{LOC_PRETOK_CPT}/{stem}.tok.idx"
                drv_b, drv_i = f"{DRV_PRETOK_CPT}/{stem}.tok.bin", f"{DRV_PRETOK_CPT}/{stem}.tok.idx"
                assert verify_tok_pair(loc_b, loc_i)[0], f"Pretokenized shard corrupt: {stem}"
                subprocess.run(["timeout", "180", "cp", "-f", loc_b, f"{drv_b}.tmp"], check=True)
                os.replace(f"{drv_b}.tmp", drv_b)
                subprocess.run(["timeout", "180", "cp", "-f", loc_i, f"{drv_i}.tmp"], check=True)
                os.replace(f"{drv_i}.tmp", drv_i)
            os.sync()

    # Pretokenize val_shard.parquet memakai NCTK_BLOB (Drive/tokenizer/tokenizer.pkl) agar 100% seragam dengan ~190 train shard & SFT!
    val_marker = f"{DRV_PRETOK_CPT}/_VAL_SHARD_BILINGUAL_V2.json"
    loc_vb, loc_vi = f"{LOC_PRETOK_CPT}/val_shard.tok.bin", f"{LOC_PRETOK_CPT}/val_shard.tok.idx"
    drv_vb, drv_vi = f"{DRV_PRETOK_CPT}/val_shard.tok.bin", f"{DRV_PRETOK_CPT}/val_shard.tok.idx"
    if not os.path.isfile(val_marker) or not verify_tok_pair(drv_vb, drv_vi)[0]:
        val_pq = f"{DRV_PARQUET_14B}/val_shard.parquet"
        assert os.path.isfile(val_pq), f"Missing {val_pq}!"
        val_flist = f"{WORK_DIR}/val_pretok_list.txt"
        with open(val_flist, "w", encoding="utf-8") as f:
            f.write(val_pq + "\n")
        print("[VAL FIX] Pretokenizing val_shard.parquet with bilingual 96K tokenizer (~15s)...", flush=True)
        run_stream([
            BIN_PRETOK,
            "--file-list", val_flist,
            "--output-dir", LOC_PRETOK_CPT,
            "--tok-blob", NCTK_BLOB,
            "--threads", "4",
        ])
        ok_v, v_docs, v_toks = verify_tok_pair(loc_vb, loc_vi)
        assert ok_v, "Pretokenized val_shard corrupt!"
        for sf, df in ((loc_vb, drv_vb), (loc_vi, drv_vi)):
            subprocess.run(["timeout", "180", "cp", "-f", sf, f"{df}.tmp"], check=True)
            os.replace(f"{df}.tmp", df)
        tmp_vm = f"{val_marker}.tmp"
        json.dump({"created_at": datetime.now(timezone.utc).isoformat(), "val_docs": v_docs, "val_tokens": v_toks}, open(tmp_vm, "w"), indent=2)
        os.replace(tmp_vm, val_marker)
        os.sync()
        print(f"[VAL FIX] Done! Clean bilingual val_shard ready: docs={v_docs}, tokens={v_toks}", flush=True)
    else:
        for sf, lf in ((drv_vb, loc_vb), (drv_vi, loc_vi)):
            if not (os.path.isfile(lf) and os.path.getsize(lf) == os.path.getsize(sf)):
                subprocess.run(["timeout", "180", "cp", "-f", sf, f"{lf}.tmp"], check=True)
                os.replace(f"{lf}.tmp", lf)
        assert verify_tok_pair(loc_vb, loc_vi)[0]

    # 7. Hitung / load horizon deterministik _CLEAN_PLAN.json (dibekukan sekali di Drive agar semua sesi resume konsisten 100%)
    if os.path.isfile(CPT_PLAN_DRV):
        cpt_plan = json.load(open(CPT_PLAN_DRV, "r", encoding="utf-8"))
        if int(cpt_plan.get("plan_version", 1)) < TARGET_PLAN_VERSION:
            cpt_plan["plan_version"] = TARGET_PLAN_VERSION
            cpt_plan["weight_decay"] = TARGET_WEIGHT_DECAY
            cpt_plan["warmdown_ratio"] = TARGET_WARMDOWN_RATIO
            cpt_plan["schedule_upgraded_at"] = datetime.now(timezone.utc).isoformat()
            tmp_p = f"{CPT_PLAN_DRV}.tmp"
            json.dump(cpt_plan, open(tmp_p, "w", encoding="utf-8"), indent=2)
            os.replace(tmp_p, CPT_PLAN_DRV)
            os.sync()
            print(
                f"[PLAN] Upgraded frozen plan -> v{TARGET_PLAN_VERSION} "
                f"(weight_decay={TARGET_WEIGHT_DECAY}, warmdown_ratio={TARGET_WARMDOWN_RATIO}): {cpt_plan}",
                flush=True,
            )
        else:
            print(f"[PLAN] Loaded frozen clean pretrain plan from Drive: {cpt_plan}", flush=True)
    else:
        total_train_toks = 0
        total_train_docs = 0
        n_train_shards = 0
        for bp in sorted(glob.glob(f"{LOC_PRETOK_CPT}/*.tok.bin")):
            if os.path.basename(bp).startswith("val_"):
                continue
            ok, nd, nt = verify_tok_pair(bp, bp.replace(".tok.bin", ".tok.idx"))
            assert ok, f"Invalid train shard: {bp}"
            total_train_docs += nd
            total_train_toks += nt
            n_train_shards += 1
        total_cpt_steps = max(1000, (int((total_train_toks * 0.98) // 65536) // 500) * 500)
        stage1_steps = max(500, (int(total_cpt_steps * 0.92) // 500) * 500)
        if stage1_steps >= total_cpt_steps:
            stage1_steps = total_cpt_steps - 500
        stage2_steps = total_cpt_steps - stage1_steps
        cpt_plan = {
            "plan_version": TARGET_PLAN_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "cpt_tag": CPT_TAG,
            "init_from": "clean_scratch_unified_bilingual_96k",
            "train_shards": n_train_shards,
            "train_docs": total_train_docs,
            "train_tokens_available": total_train_toks,
            "total_batch_size": 65536,
            "total_cpt_steps": total_cpt_steps,
            "stage1_steps": stage1_steps,
            "stage2_steps": stage2_steps,
            "cpt_tokens_planned": total_cpt_steps * 65536,
            "init_lr_frac": 1.0,
            "warmup_steps": 400,
            "warmdown_ratio": TARGET_WARMDOWN_RATIO,
            "final_lr_frac": 0.05,
            "weight_decay": TARGET_WEIGHT_DECAY,
            "save_every": 1000,
            "eval_every": 1000,
        }
        tmp_p = f"{CPT_PLAN_DRV}.tmp"
        json.dump(cpt_plan, open(tmp_p, "w", encoding="utf-8"), indent=2)
        os.replace(tmp_p, CPT_PLAN_DRV)
        os.sync()
        print(f"[PLAN] Created & froze clean pretrain plan on Drive: {cpt_plan}", flush=True)

    # 8. Deteksi checkpoint terbaru (lokal & Drive) untuk auto-resume tanpa kehilangan step
    def find_highest_valid_step(root_dir: str):
        best_step = -1
        best_name = None
        for sdir in glob.glob(os.path.join(root_dir, "step_*")):
            m = re.match(r"^step_(\d+)$", os.path.basename(sdir))
            if not m:
                continue
            if all(os.path.isfile(os.path.join(sdir, fn)) and os.path.getsize(os.path.join(sdir, fn)) > 0
                   for fn in ("weights.bin", "optim.bin", "meta.txt")):
                st = int(m.group(1))
                if st > best_step:
                    best_step = st
                    best_name = os.path.basename(sdir)
        return best_step, best_name

    loc_step, loc_sname = find_highest_valid_step(LOC_CPT_CKPT)
    drv_step, drv_sname = find_highest_valid_step(DRV_CPT_CKPT)
    if drv_step > loc_step and drv_sname:
        print(f"[RESUME] Restoring latest checkpoint {drv_sname} (step={drv_step}) from Drive -> local SSD...", flush=True)
        os.makedirs(f"{LOC_CPT_CKPT}/{drv_sname}", exist_ok=True)
        for fn in ("weights.bin", "optim.bin", "loader.bin", "meta.txt"):
            sf = f"{DRV_CPT_CKPT}/{drv_sname}/{fn}"
            if os.path.isfile(sf):
                subprocess.run(["timeout", "300", "cp", "-f", sf, f"{LOC_CPT_CKPT}/{drv_sname}/{fn}.tmp"], check=True)
                os.replace(f"{LOC_CPT_CKPT}/{drv_sname}/{fn}.tmp", f"{LOC_CPT_CKPT}/{drv_sname}/{fn}")
        open(f"{LOC_CPT_CKPT}/latest.txt", "w", encoding="utf-8").write(drv_sname + "\n")
        loc_step, loc_sname = drv_step, drv_sname

    if loc_step < 0:
        print("[CLEAN PRETRAIN] Starting clean unified-tokenizer pure-BF16 d12 pretraining (1.0x full LR, 0% tokenizer mismatch)!", flush=True)
    else:
        print(f"[CLEAN PRETRAIN] Auto-resuming from {loc_sname} (step {loc_step}/{cpt_plan['total_cpt_steps']})!", flush=True)

    # 9. Launch background runner (otomatis jalankan Stage 1 4K -> Stage 2 8K + sync permanen tiap 1000 step ke Drive 5TB!)
    runner_py = f"{WORK_DIR}/run_rust_clean_d12_bg.py"
    runner_code = f'''#!/usr/bin/env python3
import glob, json, os, re, shutil, subprocess, sys, time

REPO_DIR = {REPO_DIR!r}
BASE_DIR = {BASE_DIR!r}
BIN_TRAIN = {BIN_TRAIN!r}
LOC_PRETOK_CPT = {LOC_PRETOK_CPT!r}
TOK_BYTES_BIN = {TOK_BYTES_BIN!r}
LOC_CPT_CKPT = {LOC_CPT_CKPT!r}
DRV_CPT_CKPT = {DRV_CPT_CKPT!r}
LOC_PT_EXPORT = {LOC_PT_EXPORT!r}
DRV_PT_EXPORT = {DRV_PT_EXPORT!r}
CPT_LOG = {CPT_LOG!r}
BOS_ID = {bos_id}
VOCAB_REAL = {vocab_real}
PLAN = {cpt_plan!r}
START_STEP = {loc_step}
START_SNAME = {loc_sname!r}

os.environ["MESOSFER_BASE_DIR"] = BASE_DIR
os.environ["mesosfer_BASE_DIR"] = BASE_DIR

def sync_step_to_drive(sname: str) -> bool:
    src_dir = os.path.join(LOC_CPT_CKPT, sname)
    dst_dir = os.path.join(DRV_CPT_CKPT, sname)
    if not os.path.isfile(os.path.join(src_dir, "weights.bin")):
        return False
    os.makedirs(dst_dir, exist_ok=True)
    all_ok = True
    for fn in ("weights.bin", "optim.bin", "loader.bin", "meta.txt"):
        sf = os.path.join(src_dir, fn)
        if os.path.isfile(sf):
            tf = os.path.join(dst_dir, fn + ".tmp")
            df = os.path.join(dst_dir, fn)
            r = subprocess.run(["timeout", "300", "cp", "-f", sf, tf])
            if r.returncode == 0 and os.path.isfile(tf) and os.path.getsize(tf) == os.path.getsize(sf):
                os.replace(tf, df)
            else:
                all_ok = False
    if all_ok:
        open(os.path.join(DRV_CPT_CKPT, "latest.txt.tmp"), "w", encoding="utf-8").write(sname + "\\n")
        os.replace(os.path.join(DRV_CPT_CKPT, "latest.txt.tmp"), os.path.join(DRV_CPT_CKPT, "latest.txt"))
        subprocess.run(["timeout", "30", "cp", "-f", CPT_LOG, os.path.join(DRV_CPT_CKPT, "clean_d12.log")])
        os.sync()
    return all_ok

def trim_local_scratch_only(keep_last: int = 2):
    # HANYA membersihkan salinan scratch lokal /content (198 GB cap) SETELAH verifikasi byte-for-byte di Drive 5TB.
    # Google Drive TIDAK PERNAH disentuh atau dihapus!
    steps = []
    for d in glob.glob(os.path.join(LOC_CPT_CKPT, "step_*")):
        m = re.match(r"^step_(\\d+)$", os.path.basename(d))
        if m:
            steps.append((int(m.group(1)), os.path.basename(d), d))
    steps.sort()
    for _st, sn, ldir in steps[:-keep_last]:
        ddir = os.path.join(DRV_CPT_CKPT, sn)
        verified = all(
            os.path.isfile(os.path.join(ddir, fn))
            and os.path.getsize(os.path.join(ddir, fn)) == os.path.getsize(os.path.join(ldir, fn))
            for fn in ("weights.bin", "optim.bin", "meta.txt")
            if os.path.isfile(os.path.join(ldir, fn))
        )
        if verified:
            shutil.rmtree(ldir, ignore_errors=True)

def export_pt_milestone(step_num: int, max_seq_len: int, dev_bs: int, lf):
    sname = f"step_{{step_num:06d}}"
    pt_name = f"model_{{step_num:06d}}.pt"
    if os.path.isfile(os.path.join(DRV_PT_EXPORT, pt_name)):
        return
    src_ckpt = os.path.join(LOC_CPT_CKPT, sname)
    if not os.path.isfile(os.path.join(src_ckpt, "weights.bin")):
        src_ckpt = os.path.join(DRV_CPT_CKPT, sname)
    if not os.path.isfile(os.path.join(src_ckpt, "weights.bin")):
        return
    lf.write(f"\\n[EXPORT PT] Converting {{sname}} -> {{DRV_PT_EXPORT}}/{{pt_name}}...\\n")
    lf.flush()
    r = subprocess.run([
        sys.executable, "tools/rust_trainer/convert_to_pt.py",
        "--rust-ckpt", src_ckpt,
        "--out-dir", LOC_PT_EXPORT,
        "--depth", "12", "--aspect-ratio", "64", "--head-dim", "128",
        "--n-kv-head", "2", "--ve-layers", "2", "--window-pattern", "SSL",
        "--vocab-size", str(VOCAB_REAL), "--max-seq-len", str(max_seq_len),
        "--total-batch-size", "65536", "--device-batch-size", str(dev_bs),
        "--step", str(step_num),
    ], cwd=REPO_DIR, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode == 0:
        for fn in (f"model_{{step_num:06d}}.pt", f"meta_{{step_num:06d}}.json"):
            sf = os.path.join(LOC_PT_EXPORT, fn)
            tf = os.path.join(DRV_PT_EXPORT, fn + ".tmp")
            subprocess.run(["timeout", "300", "cp", "-f", sf, tf], check=True)
            os.replace(tf, os.path.join(DRV_PT_EXPORT, fn))
        os.sync()
        lf.write(f"[EXPORT PT OK] {{DRV_PT_EXPORT}}/{{pt_name}}\\n")
        lf.flush()

def run_stage(stage_label: str, max_seq_len: int, dev_bs: int, stop_after: int, resume_sname, lf) -> int:
    cmd = [
        BIN_TRAIN,
        "--pretok-dir", LOC_PRETOK_CPT,
        "--tok-bytes-bin", TOK_BYTES_BIN,
        "--depth", "12",
        "--aspect-ratio", "64",
        "--head-dim", "128",
        "--n-kv-head", "2",
        "--ve-layers", "2",
        "--window-pattern", "SSL",
        "--vocab-size", str(VOCAB_REAL),
        "--bos-id", str(BOS_ID),
        "--max-seq-len", str(max_seq_len),
        "--device-batch-size", str(dev_bs),
        "--total-batch-size", "65536",
        "--num-iterations", str(PLAN["total_cpt_steps"]),
        "--stop-after-step", str(stop_after),
        "--init-lr-frac", str(PLAN["init_lr_frac"]),
        "--warmup-steps", str(PLAN["warmup_steps"]),
        "--warmdown-ratio", str(PLAN["warmdown_ratio"]),
        "--final-lr-frac", str(PLAN["final_lr_frac"]),
        "--weight-decay", str(PLAN["weight_decay"]),
        "--doc-mask", "1",
        "--zero-drop", "1",
        "--sparse-emb", "1",
        "--fa25", "1",
        "--fp8", "0",
        "--eval-every", str(PLAN["eval_every"]),
        "--eval-tokens", "131072",
        "--eval-shuffle-seed", "-1",
        "--save-every", str(PLAN["save_every"]),
        "--ckpt-dir", LOC_CPT_CKPT,
        "--json-out", os.path.join(DRV_CPT_CKPT, f"clean_{{stage_label}}_summary.json"),
    ]
    if resume_sname:
        cmd += ["--resume", os.path.join(LOC_CPT_CKPT, resume_sname)]

    lf.write(f"\\n[START {{stage_label}}] {{' '.join(cmd)}}\\n")
    lf.flush()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    synced = set()
    for line in proc.stdout:
        lf.write(line)
        lf.flush()
        if line.startswith("[CKPT] Saved "):
            sname = os.path.basename(line.strip().split(" ", 2)[2])
            if sname not in synced:
                ok = sync_step_to_drive(sname)
                synced.add(sname)
                lf.write(f"[DRIVE] Synced {{sname}} -> {{DRV_CPT_CKPT}} (ok={{ok}}, permanently preserved on 5TB Drive)\\n")
                lf.flush()
                if ok:
                    st_num = int(sname.split("_")[1])
                    if st_num % 25000 == 0 or st_num in (PLAN["stage1_steps"], PLAN["total_cpt_steps"]):
                        export_pt_milestone(st_num, max_seq_len, dev_bs, lf)
                    trim_local_scratch_only(keep_last=2)
    return proc.wait()

cur_step = START_STEP
cur_sname = START_SNAME
s1 = PLAN["stage1_steps"]
tot = PLAN["total_cpt_steps"]

with open(CPT_LOG, "a", encoding="utf-8") as lf:
    rc = 0
    if cur_step < s1:
        rc = run_stage("stage1_4k", 4096, 4, s1, cur_sname if cur_step >= 0 else None, lf)
        if rc == 0:
            cur_step = s1
            cur_sname = f"step_{{s1:06d}}"
    if rc == 0 and cur_step < tot:
        rc = run_stage("stage2_8k", 8192, 2, tot, cur_sname, lf)
        if rc == 0:
            cur_step = tot
            cur_sname = f"step_{{tot:06d}}"
    if rc == 0 and cur_step >= tot:
        export_pt_milestone(tot, 8192, 2, lf)
        lf.write(f"\\n[ALL_CLEAN_PRETRAIN_DONE] Full d12 Unified-96K Pure-BF16 Pretraining completed at step {{tot}} (~{{(tot*65536)/1e9:.2f}}B tokens)!\\n")
        lf.write(f"[NEXT] Siap jalankan Clean SFT v7 di atas base checkpoint {{DRV_CPT_CKPT}}/step_{{tot:06d}}!\\n")
        lf.flush()
    elif rc != 0:
        lf.write(f"\\n[ERROR] mesosfer_train exited with rc={{rc}}\\n")
        lf.flush()
subprocess.run(["timeout", "30", "cp", "-f", CPT_LOG, os.path.join(DRV_CPT_CKPT, "clean_d12.log")])
'''
    with open(runner_py, "w", encoding="utf-8") as f:
        f.write(runner_code)
    assert snapshot_base_3b() == BASE_3B_SNAPSHOT, "CRITICAL: Base 3B snapshot changed!"
    subprocess.Popen([sys.executable, runner_py], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[LAUNCHED] Background clean unified-96K pretrain runner started! Total planned={cpt_plan['total_cpt_steps']} steps (~{cpt_plan['cpt_tokens_planned']/1e9:.2f}B pure-BF16 tokens; Stage1 4K={cpt_plan['stage1_steps']}, Stage2 8K={cpt_plan['stage2_steps']})", flush=True)
    time.sleep(3)

# 10. Live Monitor (aman di-Ctrl+C atau disconnect Colab; tinggal klik Run ulang cell ini di sesi baru untuk lanjut otomatis!)
try:
    while True:
        running = bool(subprocess.getoutput("pgrep -f '[r]un_rust_clean_d12_bg.py|[m]esosfer_train.*ckpt_clean_d12'").strip())
        clear_output(wait=True)
        print(f"=== MESOSFER d12 CLEAN UNIFIED-96K PRETRAINING (~11.4B PURE BF16, v{TARGET_PLAN_VERSION}) MONITOR ({datetime.now().strftime('%H:%M:%S')}) ===")
        print(f"Status: {'RUNNING' if running else 'FINISHED'} | Log: {CPT_LOG} | Drive: {DRV_CPT_CKPT}\n")
        if os.path.isfile(CPT_LOG):
            lines = open(CPT_LOG, "r", encoding="utf-8", errors="replace").readlines()
            val_lines = [ln for ln in lines if "Validation bpb:" in ln]
            if val_lines:
                print("--- Recent Validation BPB Milestones ---")
                print("".join(val_lines[-8:]), end="")
                print("--- Recent Training Steps ---")
            print("".join(lines[-22:]), flush=True)
        if not running:
            break
        time.sleep(10)
except KeyboardInterrupt:
    print("\n[Monitor paused — background training continues running & syncing every 1000 steps to Drive]", flush=True)
