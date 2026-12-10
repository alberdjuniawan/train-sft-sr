# SFT SR (UB-SR-02 + UB-SR-05) Training Pipeline: NVIDIA B300 & Multi-GPU

Repositori terintegrasi untuk SFT campuran dataset **Tim 2** (`ub-sr-02-sft/final/all.jsonl`) dan **Tim 5** (`sft_final_tim5_emosiConv_clean.jsonl`), dirancang agar:
- Optimal di **HPC NVIDIA B300** (`288 GB` HBM3e), sekaligus bisa di-**smoke test di GPU kecil** (`small_gpu`, otomatis fallback `FP16` bila GPU belum mendukung `BF16`).
- Bisa diuji penuh alurnya di laptop tanpa GPU lewat **Local E2E Mock Test** memakai tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt` dan cuplikan data nyata.
- Menulis semua data & checkpoint ke **disk lokal NVMe** terlebih dahulu, lalu mencadangkan ke **Google Drive (`rclone`)** + **W&B Artifacts** (fixed online via `src/config.py`) + **HF Mirror** (opsional) dengan verifikasi dan rotasi maksimal **5 checkpoint** (`1 best eval_loss + 4 terbaru`).

**Daftar Isi:**
[Struktur Repositori](#1-struktur-repositori) · [Dataset & Audit Token](#2-dataset--hasil-audit-token-lokal) · [Flow Pipeline](#3-flow-end-to-end-pipeline) · [Mode Pengujian](#4-mode-pengujian-local-e2e-mock-test-vs-real-gpu-smoke-test) · [Profil Hardware](#5-profil-hardware--pengaturan-b300-vs-gpu-lain) · [Checkpoint & Resume](#6-flow-penyimpanan--pemulihan-checkpoint) · [Panduan HPC B300](#7-tata-cara-lengkap-di-hpc-b300-dari-nol-smoke-test-sampai-full-training) · [Troubleshooting](#8-troubleshooting-singkat)

---

## 1. Struktur Repositori

```text
train-sft-sr/
├── .env.example                 # Template token HF, W&B, dan RCLONE_REMOTE_DEST
├── .gitignore                   # Abaikan data/raw/*.jsonl*, data/prepared/*.jsonl.gz, tokenized_cache/, .arrow_build/, outputs/, logs/, wandb*/, .env
├── requirements.txt             # Dependensi HPC (unsloth-zoo, fla, transformers 5.18, trl 1.14.1, peft, wandb, dll.; unsloth >= 2026.12.5 via create_venv_hpc.sh)
├── data/
│   ├── raw/                     # Dataset mentah lokal (di-ignore Git): all.jsonl & sft_final_tim5_emosiConv_clean.jsonl
│   └── prepared/                # Hasil prepare deterministik 94/3/3 + manifest.json + token_count_report.json
├── src/
│   ├── config.py                # Profil hardware (b300, a100, small_gpu) & deteksi BF16/FP16
│   ├── pedagogy.py              # Panduan pedagogi per mata pelajaran (self-contained)
│   ├── prompt_builder.py        # System prompt mentor selaras dengan penanda [EMOSI SISWA: ...]
│   ├── data_pipeline.py         # Merge, normalisasi system prompt, dedup, grouped subtopic split 94/3/3
│   ├── count_tokens.py          # Audit distribusi & max token dengan tokenizer Qwen3.5
│   ├── hf_data_sync.py          # Upload/download bundle data/prepared ke/dari repo dataset HF
│   ├── model_setup.py           # Unsloth FastModel 16-bit + RsLoRA language_model only
│   ├── rclone_sync.py           # Mirror checkpoint, periodic log sync (180s), MANIFEST, & recovery rclone
│   ├── checkpoint_mirrors.py    # Verifikasi lokal, rotasi (1 best + 4 terbaru), & stage resume lintas mirror
│   ├── train.py                 # Pretokenize (--pretokenize-only), training (messages + assistant_only_loss), W&B resume, & artifact sync
│   ├── evaluate.py              # Evaluasi held-out test (--model/--adapter, batch, vLLM, resume, ROUGE, BLEU, JSON schema, judging MAE, GPU BERTScore, W&B tables)
│   ├── compare_eval.py          # Gabung hasil Before vs After, hitung delta, buat PNG chart, & log ke run W&B via parameter CLI
│   ├── merge_and_push.py        # Merge LoRA adapter ke 16-bit & upload ke HF / rclone (--public, --upload-only)
│   ├── mock_runtime.py          # Runtime mock GPU CPU-only untuk E2E unittest & smoke mock live
│   └── run_hpc.py               # CLI terpadu untuk seluruh tahap
├── scripts/
│   ├── create_venv_hpc.sh       # Buat .venv terisolasi + install deps + daftarkan kernel JupyterLab
│   ├── setup_env.sh             # Preflight check PyTorch, CUDA/BF16, Unsloth, FLA, HF base model access, rclone, HF, W&B
│   ├── run_smoke_mock_live.py   # Smoke test lokal verbose tanpa GPU (W&B grafik/artifact + HF + resume nyata)
│   ├── run_smoke_small_gpu.sh   # Smoke test nyata GPU kecil (Qwen/Qwen3.5-0.8B, 10 step, subset kecil)
│   ├── run_b300.sh              # Launcher B300 (pretokenize -> train/auto-resume -> rclone flush on exit)
│   └── sync_rclone.sh           # Helper manual push/pull/status via rclone
└── tests/                       # 47 unit test & E2E mock test (jalan di laptop dalam ~7 detik)
```

---

## 2. Dataset & Hasil Audit Token Lokal

Bundle [data/prepared](data/prepared) sudah dibangun secara deterministik (`seed=42`, grouped by `(jenjang, kelas, mapel, bab, sub_bab)`) dan diverifikasi dengan tokenizer `aitf-ub-b2-2026/ub-sr-all-cpt` ([manifest.json](data/prepared/manifest.json), [token_count_report.json](data/prepared/token_count_report.json)):

| Split | Tim 2 | Tim 5 Multi-turn | Total Percakapan | Target Assistant | ChatML Tokens | Max Token |
|---|---:|---:|---:|---:|---:|---:|
| `train` (`94%`) | `24.696` | `39.372` | `64.068` | `303.913` | `279.000.788` | `11.838` |
| `validation` (`3%`) | `513` | `1.602` | `2.115` | `11.979` | `9.660.579` | `9.222` |
| `test` (`3%`) | `513` | `1.597` | `2.110` | `11.817` | `9.523.525` | `8.411` |
| **Total** | **`25.722`** | **`42.571`** | **`68.293`** | **`327.709`** | **`298.184.892`** | **`11.838`** |

- **`0` record melebihi `12.288` token** (`max_seq_length=12288` di profil `b300` menampung 100% dataset tanpa pemotongan).
- Seluruh `42.571` percakapan Tim 5 memakai tag **`[EMOSI SISWA: ...]`** dan [prompt_builder.py](src/prompt_builder.py) menyelaraskan system prompt mentor secara konsisten untuk kedua sumber.
- **Catatan transfer ke GitHub & HPC:** file `.jsonl` dan `.jsonl.gz` di-ignore di `.gitignore` agar repo tetap ringan di GitHub; pindahkan folder `data/prepared/` (`431 MB`) ke HPC via `rsync`/`scp` atau melalui repo dataset private Hugging Face memakai `src/hf_data_sync.py`.

---

## 3. Flow End-to-End Pipeline

```text
[1. LAPTOP - PERSIAPAN & AUDIT]
  • data_pipeline.py -> hasilkan data/prepared/*.jsonl.gz + manifest.json (431 MB)
  • count_tokens.py  -> verifikasi max token = 11.838 <= 12.288
  • python3 -m unittest discover -s tests -v -> verifikasi logika + E2E mock

        │
        ▼
[2. TRANSFER & SETUP HPC]
  • Kirim repo + data/prepared/ (via rsync/scp atau git clone + hf_data_sync.py download)
  • Kredensial: pakai login CLI di A100 (wandb login + hf auth login) atau env var / .env di HPC B300
  • Buat .venv + kernel: bash scripts/create_venv_hpc.sh
  • Setup rclone Drive (opsional smoke, wajib aman B300) + cek: bash scripts/setup_env.sh

        │
        ▼
[3. SMOKE TEST NYATA DI HPC A100 / GPU KECIL (DISARANKAN SEBELUM B300)]
  • bash scripts/run_smoke_small_gpu.sh --profile a100   (atau tanpa --profile untuk small_gpu)
  • Pakai Qwen/Qwen3.5-0.8B pada subset kecil (16 train / 8 val, 10 step) -> cek grafik & artifact W&B

        │
        ▼
[4. FULL TRAINING DI B300: bash scripts/run_b300.sh]
  • Tahap 1 (--pretokenize-only): pin template nothink & bangun Arrow cache batched ke NVMe (shard_size=25.000, dataset_num_proc=16) + .complete
  • Tahap 2 (train.py): BF16, adamw_torch_fused, micro_bs=8 x grad_acc=4 (eff_bs=32, 64.068 percakapan messages + assistant_only_loss=True -> 2.003 step), eval_bs=8 (140 val)
  • Tiap 100 step: simpan lokal -> rclone Drive -> W&B Artifacts -> HF Mirror; pilih best eval_loss + simpan best_adapter/ + 20 validation_generation
  • Tiap 180 detik (background): sync log & wandb_run_id.txt ke Drive
  • Jika job mati / pindah node: jalankan lagi bash scripts/run_b300.sh -> auto --resume

        │
        ▼
[5. MERGE 16-BIT, EVALUASI BEFORE VS AFTER KE W&B, & BERSIHKAN KREDENSIAL]
  • python3 src/run_hpc.py merge --profile b300 ... (merge best_adapter -> 16-bit & push HF; dukung --public / --upload-only)
  • python3 src/run_hpc.py evaluate --model outputs/merged_b300_16bit ... (evaluasi After SFT pada 300 sampel seimbang + 2.110 eval_loss)
  • python3 src/run_hpc.py evaluate --model aitf-ub-b2-2026/ub-sr-all-cpt ... (evaluasi Before SFT pada 300 sampel yang sama)
  • python3 src/run_hpc.py compare --before-dir ... --after-dir ... --run-dir ... (gabung Before vs After + PNG chart ke run training W&B via parameter)
  • Di HPC pemerintah: hapus .env / .rclone.conf sementara setelah sync terverifikasi
```

---

## 4. Mode Pengujian: Local E2E Mock Test vs Real GPU Smoke Test

Pipeline ini mendukung **2 level pengujian** sebelum full run B300:

### A. Local E2E Mock Test & Live Mock Smoke di Laptop (Tanpa GPU / Tanpa Install CUDA)
Disediakan di [tests/test_local_e2e_mock.py](tests/test_local_e2e_mock.py) (offline) dan [scripts/run_smoke_mock_live.py](scripts/run_smoke_mock_live.py) (online ke W&B & HF nyata tanpa perlu download PyTorch CUDA `2,7 GB`):

```bash
uv venv .venv
```
*(atau memakai venv bawaan Python: `python3 -m venv .venv`)*

Pasang dependensi ringan untuk evaluasi & testing:
```bash
uv pip install --python .venv/bin/python wandb rouge-score sacrebleu transformers==5.18.0 huggingface-hub jinja2
```

1. **Offline unittest lengkap** (47 test, tanpa jaringan/kredensial/GPU):
```bash
.venv/bin/python -m unittest discover -s tests -v
```

2. **Live verbose smoke mock di laptop** (butuh `.env`: push nyata ke HF Mirror & grafik/Artifact W&B + uji resume):
```bash
.venv/bin/python -u scripts/run_smoke_mock_live.py
```

**Kegunaan & yang benar-benar diuji tanpa mock:**
- Memvalidasi SHA-256 `manifest.json` dan membaca cuplikan data nyata dari `data/prepared/` (default `16` train / `8` val / `4` test seimbang antar-task).
- Menjalankan `iter_conversation_examples()` / `iter_examples()` memakai **tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt`** dan memverifikasi kesamaan token ID & label mask dengan `_pin_nothink_chat_template()`.
- Menjalankan orkestrasi penuh `train.main()` untuk 3 tahap berturut-turut:
  1. `--pretokenize-only` → membangun shard cache dan marker `.complete`.
  2. Training awal (step `1..5` pada mode live) → reuse cache, mengirim grafik `train/*` & `eval/loss` ke W&B online, menyimpan `checkpoint-5`, melakukan rotasi lokal, sinkronisasi ke HF Mirror / W&B Artifact nyata, lalu simulasi job terhenti.
  3. Simulasi pindah node (menghapus direktori run lokal) lalu `--resume` → memulihkan `wandb_run_id.txt` & `checkpoint-5` dari mirror nyata, menyambung run W&B yang sama (`resume="allow"`) hingga step `10`, mengevaluasi `validation_generation_samples.jsonl` (`ROUGE`, `BLEU`, JSON schema, tabel sampel W&B), serta upload `best_adapter/` ke HF.

**Batas kejujuran test lokal ini:**
- `torch`, `unsloth`, `fla`, `trl`, `datasets`, `wandb`, dan binary `rclone` disimulasikan (*mock*) karena laptop tanpa environment HPC penuh; artinya kompatibilitas kernel CUDA/Triton/FLA dan pemakaian VRAM riil tetap wajib dicek dengan smoke test GPU nyata di HPC.

### B. Real Smoke Test di HPC dengan GPU Lebih Kecil (`small_gpu`)
Untuk menguji eksekusi CUDA, `FastModel`, `assistant_only_loss`, checkpointing, dan `rclone`/W&B di GPU nyata sebelum menyewa B300:

```bash
bash scripts/run_smoke_small_gpu.sh
```

**Cara kerja & pengaturan data pada Real Smoke Test:**
- **Dataset kecil otomatis (`16` train / `8` val seimbang antar-task):** meski memakai folder `data/prepared/` yang sama (`68.293` percakapan), mode `--smoke-test` otomatis mengambil **subset kecil seimbang** via `balanced_by_task()` (`--max-train-records 16`, `--max-validation-records 8`), berjalan `10` optimizer step (`eval_steps=5`), dengan cache terpisah (`cache_key` khusus `Qwen/Qwen3.5-0.8B` & limit smoke) sehingga tidak mengganggu cache full training `ub-sr-all-cpt`.
- **Aman untuk GPU lebih kecil (T4/L4/V100/A100):**
  - Memakai model kecil `Qwen/Qwen3.5-0.8B`, `micro_bs=1`, `grad_acc=2`, `max_length=4096`.
  - Otomatis cek compute capability: jika GPU belum mendukung `BF16` (`SM < 8.0`, mis. T4/V100), otomatis **fallback ke `FP16`**.
  - `--smoke-filter-overlong` aktif hanya saat `--smoke-test` agar sampel panjang `> 4096` dilewati tanpa gagal (sedangkan full run B300 melarang pemotongan/filter).
  - `--allow-torch-attention` aktif pada `run_smoke_small_gpu.sh` sebagai fallback bila `fla` belum tersedia di GPU kecil (sedangkan `b300` mewajibkan FLA).
- **Pengaturan W&B otomatis & fixed online dari `src/config.py`:**
  - Recording W&B (`wandb_mode="online"`) dan W&B Checkpoint Artifacts (`enable_wandb_ckpt_artifact=True`) dikunci aktif di `src/config.py` tanpa opsi untuk mematikan logging W&B.
  - Smoke test (`--smoke-test`) otomatis masuk ke project `aitf-sr5-sft-smoke`, sedangkan full run & ablasi masuk ke `aitf-sr5-sft`.
  - Autentikasi otomatis membaca login CLI yang sudah ada di HPC (`wandb login` via `~/.netrc` dan `hf auth login` via cache HF), tanpa wajib membuat `.env` (`WANDB_API_KEY` / `HF_TOKEN` hanya opsional jika belum login CLI).
  - Smoke test default (otomatis W&B online ke `aitf-sr5-sft-smoke`):
    ```bash
    bash scripts/run_smoke_small_gpu.sh
    ```
  - Contoh smoke test langsung di HPC A100:
    ```bash
    bash scripts/run_smoke_small_gpu.sh --profile a100
    ```

---

## 5. Profil Hardware & Pengaturan B300 vs GPU Lain

| Profil (`--profile`) | Model Default | Precision | `micro_bs × grad_acc` | `eval_bs` | Optimizer | FLA Dispatch | `dataset_num_proc` |
|---|---|---|---:|---:|---|---|---:|
| `b300` | `aitf-ub-b2-2026/ub-sr-all-cpt` | BF16 wajib | `8 × 4` (eff. `32`) | `8` | `adamw_torch_fused` | Wajib | `min(16, cpu)` |
| `a100` | `aitf-ub-b2-2026/ub-sr-all-cpt` | BF16 wajib | `2 × 4` (eff. `8`) | `2` | `adamw_8bit` | Wajib | `min(8, cpu)` |
| `small_gpu` | `Qwen/Qwen3.5-0.8B` | Auto BF16 / FP16 | `1 × 4` (`1 × 2` smoke) | `1` | `adamw_8bit` | Opsional saat smoke | `min(4, cpu)` |

- Seluruh build Arrow sementara ditulis ke disk lokal `data/prepared/.arrow_build` (bukan `/content/...`), lalu dibersihkan otomatis setelah shard masuk ke `data/prepared/tokenized_cache/<cache_key>/`.

---

## 6. Flow Penyimpanan & Pemulihan Checkpoint

```text
[A] TIAP 100 STEP (on_save)
  1. Simpan ke Disk Lokal NVMe: outputs/runs/<run_name>/checkpoints/checkpoint-<step>/
     └─ Verifikasi 7 file wajib > 0 byte & global_step == step
     └─ Rotasi lokal: sisakan maks 5 (1 best eval_loss + 4 terbaru)

  2. Mirror & Verifikasi Remote:
     ├─ rclone Drive (jika RCLONE_REMOTE_DEST diisi)
     │    └─ rclone copy (--transfers 8, timeout 300s) -> cek via rclone lsjson
     │    └─ tulis MANIFEST.json + sync log/wandb_run_id.txt -> pangkas remote maks 5
     ├─ W&B Artifacts (fixed aktif via src/config.py)
     │    └─ upload ckpt-<run_name>-<step> (alias latest, step-N, best) -> cek COMMITTED -> maks 5
     └─ HF Mirror (jika HF_MIRROR_REPOS diisi & token/login HF aktif)
          └─ upload_folder -> cek list_repo_tree -> 1 commit MANIFEST.json + wandb_run_id.txt + pangkas maks 5

[B] BACKGROUND & SHUTDOWN
  • PeriodicRcloneLogSync tiap 180 detik (jika RCLONE_REMOTE_DEST diisi) sync log & wandb_run_id.txt ke Drive.
  • Saat selesai / kena SIGINT/SIGTERM: flush akhir log, wandb_run_id.txt, metrik, & best_adapter/.

[C] SAAT --resume (Lokal atau Pindah Node Baru)
  1. Pulihkan wandb_run_id.txt dari Drive atau HF Mirror (bila hilang lokal) -> sambung run W&B yang sama.
  2. Pindai checkpoint lengkap lintas Lokal, rclone Drive, HF Mirror, & W&B Artifacts.
  3. Ambil global_step tertinggi (tie-break: local > drive > rclone > hf > wandb).
  4. Ikut unduh best_model_checkpoint jika berbeda step & tulis ulang path-nya ke lokal.
```

---

## 7. Tata Cara Lengkap di HPC B300 (Dari Nol, Smoke Test, sampai Full Training)

Panduan ini disusun berurutan dari node **B300** yang masih kosong hingga **smoke test**, **full training**, **evaluasi**, dan **merge** (berlaku juga untuk A100 maupun HPC pemerintah tanpa `wandb login`/`hf auth login` di `$HOME`).

---

### Langkah 1: Clone Repositori & Siapkan `.env` (Plus Dataset `data/prepared/`)

1. **Di node B300**, clone repositori terlebih dahulu:
   ```bash
   git clone https://github.com/alberdjuniawan/train-sft-sr.git
   ```
   Lalu masuk ke folder repositori:
   ```bash
   cd train-sft-sr
   ```
2. **Siapkan `.env` dari template atau salin dari laptop:**
   Salin file `.env` yang sudah dikonfigurasi dari laptop ke root folder `train-sft-sr` di B300 (atau buat baru dari `.env.example`: `cp .env.example .env`) lalu kunci izinnya:
   ```bash
   chmod 600 .env
   ```
   Pastikan isi utama `.env` lengkap sesuai kebutuhan:
   - `HF_TOKEN=...` *(jika memakai **fine-grained token**, aktifkan izin **Read** ke org `aitf-ub-b2-2026` / `aitf-ub-b2-2026/ub-sr-all-cpt`, dan izin **Write** ke org `aitf-ub-b2-2026` atau repo `HF_MIRROR_REPOS` / `HF_PREPARED_REPO` / repo model akhir `ub-sr-all-sft`)*
   - `WANDB_API_KEY=...`, `WANDB_BASE_URL=...`, `WANDB_ENTITY=...`, `WANDB_PROJECT=aitf-sr-sft` (atau nama project W&B tujuan)
   - `HF_PREPARED_REPO=<user>/<repo_dataset_prepared>`
   - `HF_MIRROR_REPOS=<user>/<repo_checkpoint_mirror>`
   - `RCLONE_REMOTE_DEST=` (biarkan kosong jika checkpoint cukup ke lokal + HF Mirror + W&B Artifacts; lihat `.env.example` untuk opsi `RCLONE_BWLIMIT` & `RCLONE_LOG_INTERVAL`)
3. **Dataset `data/prepared/` (`431 MB`):**
   - **Otomatis lewat `run_b300.sh` (disarankan):** jika `HF_PREPARED_REPO` terisi di `.env`, skrip [`scripts/run_b300.sh`](scripts/run_b300.sh) otomatis mengunduh `data/prepared/` pada run pertama saat folder tersebut belum ada (dilakukan setelah `.venv` selesai dibuat pada Langkah 2).
   - **Atau `rsync` langsung dari laptop (opsional jika tidak via HF):**
     ```bash
     rsync -avP data/prepared/ user@hpc:/path/ke/train-sft-sr/data/prepared/
     ```

---

### Langkah 2: Buat `.venv` Terisolasi (+ Opsional Kernel JupyterLab)

Di dalam folder `train-sft-sr`:

- **Pilihan 1 (umum):** venv baru + install PyTorch & `requirements.txt` + daftarkan kernel Jupyter:
  ```bash
  bash scripts/create_venv_hpc.sh
  ```
- **Pilihan 2 (container HPC yang sudah punya PyTorch/CUDA bawaan):**
  ```bash
  bash scripts/create_venv_hpc.sh --system-torch
  ```
- *(Opsional)* tambahkan `--no-kernel` jika hanya run lewat terminal / `sbatch` tanpa Jupyter:
  ```bash
  bash scripts/create_venv_hpc.sh --no-kernel
  ```

> **Catatan:** Jika HPC menyediakan mirror wheel PyTorch CUDA tertentu, export `TORCH_INDEX_URL=...` sebelum menjalankan `create_venv_hpc.sh`.

Aktifkan `.venv` untuk sesi terminal saat ini:
```bash
source .venv/bin/activate
```

*(Opsional jika ingin mengunduh `data/prepared/` secara manual sebelum `run_b300.sh`)*, jalankan berurutan memakai `.venv/bin/python` setelah `.venv` selesai dibuat:

Muat variabel `.env` ke shell saat ini (jalankan berurutan di sesi terminal yang sama):
```bash
set -a
```
```bash
source .env
```
```bash
set +a
```
Unduh dataset `data/prepared/` dari Hugging Face:
```bash
.venv/bin/python src/hf_data_sync.py download --repo "$HF_PREPARED_REPO" --output-dir data/prepared
```
Verifikasi ukuran & kelengkapan file:
```bash
ls -lh data/prepared/manifest.json data/prepared/*.jsonl.gz
```

---

### Langkah 3: Kredensial HF & W&B (Lewati Jika `.env` Sudah Disalin di Langkah 1)

Pipeline mendahulukan environment variable (`HF_TOKEN`, `WANDB_API_KEY`) jika diisi, lalu otomatis fallback ke login CLI (`~/.cache/huggingface/token` dan `~/.netrc`).

#### Opsi A: HPC A100 Pribadi yang Sudah `wandb login` & `hf auth login`
- **Tidak perlu membuat `.env`**.
- Pastikan saja sebelumnya di node tersebut kamu sudah login (`hf auth login` dan `wandb login`).
- Perilaku W&B otomatis:
  - Jika `wandb login` standar (`api.wandb.ai`), metrik & Artifact smoke test otomatis dikirim ke project `aitf-sr5-sft-smoke` di akun W&B milikmu.
  - Jika `wandb login --host=https://api.forge.coreweave.com`, otomatis mengarah ke entity `nevadakenzie-brawijaya-university` dan project `aitf-sr5-sft-smoke`.

#### Opsi B: HPC Pemerintah / Shared Node (Pakai Env Variable / `.env`, Tanpa Login CLI)
Agar tidak meninggalkan token di `~/.netrc` atau `~/.cache/huggingface/token` di node bersama:

- **Sub-opsi B1 (`export` langsung di shell atau skrip `sbatch` SLURM, tanpa file token di disk):**
  ```bash
  export HF_TOKEN="hf_xxxxxxxxxxxxxxxxx"
  ```
  ```bash
  export WANDB_API_KEY="xxxxxxxxxxxxxxxxx"
  ```
  Opsional jika backup Drive aktif:
  ```bash
  export RCLONE_REMOTE_DEST="gdrive:AITF_B300_SFT"
  ```
  Opsional untuk mengisolasi cache model HF ke folder kerja agar `$HOME` bersih:
  ```bash
  export HF_HOME="$PWD/outputs/.hf_home"
  ```
- **Sub-opsi B2 (pakai `.env` lokal berizin ketat `chmod 600`):**
  Salin template `.env.example`:
  ```bash
  cp .env.example .env
  ```
  Kunci izin file:
  ```bash
  chmod 600 .env
  ```
  Lalu buka `.env`, uncomment, dan isi `HF_TOKEN`, `WANDB_API_KEY`, dan `RCLONE_REMOTE_DEST` (jika pakai Drive).
- **Penting untuk akun W&B saat pakai env var:**
  - Jika `WANDB_API_KEY` berasal dari **CoreWeave Forge** (`https://forge.coreweave.com/wandb`), cukup isi `WANDB_API_KEY` saja (default di `src/config.py` sudah `https://api.forge.coreweave.com` + entity `nevadakenzie-brawijaya-university`).
  - Jika `WANDB_API_KEY` berasal dari **`wandb.ai` biasa** (bukan Forge), tambahkan juga:
    ```bash
    export WANDB_BASE_URL="https://api.wandb.ai"
    ```
    ```bash
    export WANDB_ENTITY="<username_atau_team_wandb_kamu>"
    ```
  - Jika menjalankan `python3 src/hf_data_sync.py` secara terpisah dan memakai `.env`, jalankan `set -a`, `source .env`, lalu `set +a` terlebih dahulu.

---

### Langkah 4: Setup `rclone` Google Drive Headless (Opsional jika Sudah Pakai HF Mirror + W&B Artifacts)

Lewati langkah ini jika backup checkpoint sudah cukup memakai **HF Mirror (`HF_MIRROR_REPOS`) + W&B Artifacts** (lebih cepat dan tidak perlu login Google Drive di node B300). Aktifkan langkah ini hanya jika tetap menginginkan salinan tambahan ke Google Drive:

1. Install `rclone` ke user space jika belum terpasang (tanpa `sudo`):
   ```bash
   mkdir -p ~/.local/bin
   ```
   ```bash
   curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
   ```
   Ekstrak binary `rclone` ke `~/.local/bin/`:
   ```bash
   unzip -j /tmp/rclone.zip '*/rclone' -d ~/.local/bin/
   ```
   Beri izin eksekusi:
   ```bash
   chmod +x ~/.local/bin/rclone
   ```
   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   ```
2. *(Opsional khusus HPC pemerintah agar token Drive tidak masuk `~/.config/rclone/rclone.conf`)*: arahkan lokasi config ke folder proyek yang gampang dihapus setelah selesai (tambahkan baris ini ke `.env` jika memakai `run_b300.sh` mode background):
   ```bash
   export RCLONE_CONFIG="$PWD/.rclone.conf"
   ```
3. Di **laptop** (punya browser), jalankan:
   ```bash
   rclone authorize "drive"
   ```
   Login ke Google Drive lalu salin token JSON hasil output terminal.
4. Di **HPC**, jalankan `rclone config` lalu pilih berturut-turut: `n` -> nama `gdrive` -> pilih `drive` -> kosongkan client id & secret -> scope `1` -> auto config browser pilih **`n`** -> paste token JSON -> simpan `y`.
5. Uji folder remote & aktifkan env/config:
   ```bash
   rclone mkdir gdrive:AITF_B300_SFT
   ```
   Cek isi folder remote:
   ```bash
   rclone lsd gdrive:AITF_B300_SFT
   ```
   Lalu set di shell atau `.env`:
   ```bash
   export RCLONE_REMOTE_DEST="gdrive:AITF_B300_SFT"
   ```

---

### Langkah 5: Preflight Check Environment Sebelum Run

Jalankan pemeriksaan sebelum membakar jam GPU:

```bash
bash scripts/setup_env.sh
```

Pastikan output menampilkan:
- `[OK]` untuk `torch`, `unsloth`, `transformers`, `trl`, `peft`, `datasets`, `huggingface_hub`, `wandb` (dan `fla` untuk profil `b300`/`a100`).
- `CUDA available: True`, deteksi GPU (`A100` / `B300`), serta `BF16: True` (untuk `A100`/`B300`).
- `HF auth: OK (...)`, `HF base model access: OK (aitf-ub-b2-2026/ub-sr-all-cpt)`, dan `W&B auth: OK (...)`.

---

### Langkah 6: Smoke Test Cepat di HPC B300 (Cek Pipeline, HF Mirror, Resume, & Grafik W&B)

Sebelum memulai full training ribuan step, lakukan smoke test singkat di **B300** (`Qwen/Qwen3.5-0.8B`, `16` train / `8` val seimbang antar-task, `10` optimizer step, `eval_steps=5`, tidak mengganggu cache model full training). Estimasi waktu eksekusi smoke test saja sekitar `1-3` menit (atau `4-8` menit bila dihitung dari node baru termasuk `.venv` dan unduh `data/prepared/`):

Tetapkan nama run smoke test dengan timestamp:
```bash
SMOKE_RUN="smoke-b300-$(date +%Y%m%d-%H%M%S)"
```
Jalankan smoke test di background (`nohup` bawaan `run_b300.sh`):
```bash
bash scripts/run_b300.sh --run-name "$SMOKE_RUN" --smoke-test --smoke-filter-overlong --max-length 4096 --wandb-project aitf-sr-sft-smoke
```
Pantau log smoke test secara real-time:
```bash
tail -F "logs/${SMOKE_RUN}.log"
```

Catatan alternatif:
- Jika memakai `bash scripts/run_smoke_small_gpu.sh --profile b300` (atau `--profile a100` / default T4), pastikan `data/prepared/` sudah diunduh lebih dulu (`hf_data_sync.py download`) karena `run_smoke_small_gpu.sh` tidak mengunduh dataset otomatis.
- Bila `WANDB_PROJECT` di `.env` diisi (mis. `aitf-sr-sft`), flag `--wandb-project aitf-sr-sft-smoke` menjaga metrik smoke test tetap terpisah dari dashboard full run (bila `WANDB_PROJECT` tidak diset, fallback default di `src/config.py` memakai `aitf-sr5-sft-smoke`).

**Checklist verifikasi setelah smoke test selesai:**
1. **Log `logs/smoke-b300-*.log`:** pastikan muncul `FLA dispatch: fla.ops.gated_delta_rule`, `Tokenizing shard` / `Reuse cache`, mask `assistant_only_loss` valid, `[CKPT_SUCCESS][local]`, `[CKPT_SUCCESS][hf_1]`, `[CKPT_SUCCESS][wandb_artifact]`, lalu `Training selesai`.
2. **Output lokal `outputs/runs/<run_name>/`:** pastikan terbentuk `checkpoints/checkpoint-5`, `checkpoints/checkpoint-10`, `best_adapter/`, `validation_metrics.json`, `validation_generation_samples.jsonl`, dan `wandb_run_id.txt`.
3. **Dashboard W&B & Repo HF Mirror:** pastikan muncul grafik `train/loss`, `eval/loss`, `train/learning_rate`, `train/grad_norm`, metrik `validation_generation/*`, tabel `validation_generation/samples`, Artifact `ckpt-...-5` & `ckpt-...-10`, serta folder `runs/<run_name>/` di HF Mirror.
4. *(Opsional sebelum full run)*: uji `5` step memakai model asli dengan `bash scripts/run_b300.sh --fg --max-steps 5 --eval-steps 5 --skip-generation-eval --run-name bench-b300` (bisa bandingkan default `8 x 4` vs dengan `--no-gradient-checkpointing` atau `--micro-bs 16 --grad-acc 2`) untuk memantau kecepatan per step dan `peak VRAM` B300.
5. *(Opsional)* uji cepat `evaluate.py` pada subset seimbang (`15` percakapan mencakup seluruh task `tim2` & `tim5`) beserta `BERTScore` dan tabel/metrik `test/*` di W&B:
   ```bash
   nohup .venv/bin/python -u src/evaluate.py --prepared-dir data/prepared --adapter outputs/runs/<nama_run_smoke>/best_adapter --output-dir outputs/eval_smoke_check --profile b300 --max-test-rows 15 --generation-samples 15 --run-name eval-smoke-b300 --wandb-project aitf-sr-sft-smoke > logs/eval_smoke_check.log 2>&1 < /dev/null &
   ```

---

### Langkah 7: Full Training & Auto-Resume di HPC B300

Setelah smoke test lulus di node **B300**:

1. Pastikan `.env`, `.venv`, dan `data/prepared/` siap lewat `bash scripts/setup_env.sh` (`BF16: True`, `HF auth: OK`, `W&B auth: OK`).
2. Jalankan full training:
   - **Opsi 1 (disarankan untuk sesi SSH/Jupyter):** mode background dengan `nohup` + `flock` lock bawaan:
     ```bash
     bash scripts/run_b300.sh
     ```
     Pantau log full training secara real-time:
     ```bash
     tail -F logs/sft-mixed-tim2-tim5-b300.log
     ```
   - **Opsi 2:** mode foreground (untuk job script `sbatch` SLURM atau melihat langsung di terminal):
     ```bash
     bash scripts/run_b300.sh --fg
     ```
3. **Yang berjalan otomatis di dalam `run_b300.sh`:**
   - **Auto-download dataset:** jika `data/prepared/manifest.json` belum ada dan `HF_PREPARED_REPO` terisi, dataset langsung diunduh dari Hugging Face.
   - **Tahap 1 (`--pretokenize-only`):** memverifikasi checksum `manifest.json`, melakukan pin template `qwen3_5_nothink_training` via `_pin_nothink_chat_template()` agar `unsloth_zoo` mengeksekusi tokenisasi batched (`_batch_token_lengths`, `shard_size=25.000`, `dataset_num_proc=16`), lalu membangun Arrow `tokenized_cache/` tanpa memotong `1` token pun pada `max_length=12288`. Jika cache lengkap sudah ada, tahap ini langsung *reuse*.
   - **Tahap 2 (`train.py`):** training `aitf-ub-b2-2026/ub-sr-all-cpt` (`BF16`, `adamw_torch_fused`, `micro_bs=8`, `grad_acc=4`, eff. `32`, `64.068` percakapan `messages` dengan `assistant_only_loss=True` -> `2.003` step, opsional `--expand-turns` bila ingin mode ekspansi turn `296.751` contoh, `lora_r=32`, `lora_alpha=45`, `lr=4e-5`), mengirim metrik & checkpoint Artifacts ke project W&B (`WANDB_PROJECT` di `.env`, mis. `aitf-sr-sft`, atau fallback `aitf-sr5-sft` di `src/config.py`), sync checkpoint tiap `100` step ke lokal + HF Mirror (`HF_MIRROR_REPOS`) + `rclone` (jika `RCLONE_REMOTE_DEST` diisi), memuat ulang `best_checkpoint` (`load_best_model_at_end=True`), mengevaluasi `20` sampel `validation_generation`, serta meng-upload `best_adapter/` ke HF Mirror.
   - *(Referensi run `B300` aktual `sft-mixed-tim2-tim5-b300` di `NVIDIA B300 SXM6 AC`: `2003/2003` step selesai dalam `~4 jam 52 menit`, `train_loss=0.5734`, `best=checkpoint-1400` dengan `eval_loss=0.8019`, `peak VRAM=184.56 GB`.)*
4. **Jika job terhenti atau pindah node B300 baru (`--resume` otomatis):**
   - **Di node yang sama:** jalankan ulang `bash scripts/run_b300.sh` (atau `--fg`). Skrip mendeteksi checkpoint lokal / `HF_MIRROR_REPOS` / `RCLONE_REMOTE_DEST` dan otomatis menyertakan `--resume`.
   - **Jika pindah ke node B300 baru:** cukup `git clone`, salin `.env`, buat `.venv` (`scripts/create_venv_hpc.sh`), lalu jalankan `bash scripts/run_b300.sh`. Skrip otomatis mengunduh `data/prepared/` (jika `HF_PREPARED_REPO` diset), mendeteksi checkpoint di `HF_MIRROR_REPOS` (via `hf_has_checkpoints()`), memulihkan `wandb_run_id.txt` & checkpoint tertinggi, lalu melanjutkan training di run W&B yang sama.
   - *(Opsional jika memakai Drive `rclone`)*: cek status lewat `bash scripts/sync_rclone.sh status` atau tarik manual via `bash scripts/sync_rclone.sh pull`.

---

### Langkah 8: Merge Model 16-Bit, Evaluasi Held-Out Test (W&B), & Catatan Inference

Setelah full training selesai (`outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter` terbentuk), jalankan satu per satu:

Pastikan folder `logs/` ada:
```bash
mkdir -p logs
```
1. **Merge `best_adapter` menjadi model `16-bit` penuh dan push ke Hugging Face (`aitf-ub-b2-2026/ub-sr-all-sft`):**
   *(Gunakan `--public` jika kuota private storage org HF penuh, karena kuota private 100 GB terpisah dari repo public.)*
```bash
nohup .venv/bin/python -u src/run_hpc.py merge --adapter outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter --output-dir outputs/merged_b300_16bit --profile b300 --push-repo aitf-ub-b2-2026/ub-sr-all-sft --public > logs/merge_b300.log 2>&1 < /dev/null &
```
Pantau log merge (tunggu selesai penuh sebelum memulai evaluasi dari folder `outputs/merged_b300_16bit`):
```bash
tail -F logs/merge_b300.log
```
*(Jika hasil merge lokal `outputs/merged_b300_16bit` sudah ada dan kamu hanya ingin upload ulang atau mengubah visibility ke public tanpa merge ulang `10` shard, gunakan `--upload-only`:)*
```bash
nohup .venv/bin/python -u src/run_hpc.py merge --output-dir outputs/merged_b300_16bit --push-repo aitf-ub-b2-2026/ub-sr-all-sft --public --upload-only > logs/upload_sft_public.log 2>&1 < /dev/null &
```

2. **Evaluasi model final `outputs/merged_b300_16bit` & log ke W&B:**
   - Memakai `--model outputs/merged_b300_16bit` agar bobot final `16-bit` setelah merge dievaluasi langsung melalui `transformers` native (menghindari bug left-padding Unsloth `#3699` dan menguji kualitas model akhir).
   - `eval_loss` dihitung pada **seluruh `2.110` percakapan `test`**.
   - `--generation-samples 300 --generation-batch-size 16` mengambil **`20` sampel per stratum × ke-15 strata `tim2`/`tim5`** (`180` `tim2` + `120` `tim5`), tanpa pemotongan `max_new_tokens`, melakukan atomic `--resume` per batch ke `held_out_test_predictions.jsonl`, menghitung `BERTScore` di GPU, lalu mengirim seluruh metrik `test/*` beserta tabel interaktif `test/summary_by_task` dan `test/samples` ke W&B:
```bash
nohup .venv/bin/python -u src/run_hpc.py evaluate --prepared-dir data/prepared --model outputs/merged_b300_16bit --output-dir outputs/eval_b300 --profile b300 --generation-samples 300 --generation-batch-size 16 --resume --run-name eval-b300-sft-300 --wandb-project aitf-sr-sft > logs/eval_b300.log 2>&1 < /dev/null &
```
Pantau log evaluasi:
```bash
tail -F logs/eval_b300.log
```
*(Opsional: untuk evaluasi penuh ke-`2.110` baris generasi via server vLLM terpisah gunakan `--generation-samples 0 --vllm-url http://127.0.0.1:8000/v1 --vllm-concurrency 24 --skip-loss`.)*

3. **Evaluasi model BEFORE SFT (`aitf-ub-b2-2026/ub-sr-all-cpt`) pada `300` soal `test` yang persis sama:**
   Karena `balanced_rows()` deterministik, ke-`300` soal `test` dan ke-`2.110` baris `eval_loss` yang dievaluasi persis identik dengan langkah 2:
```bash
nohup .venv/bin/python -u src/run_hpc.py evaluate --prepared-dir data/prepared --model aitf-ub-b2-2026/ub-sr-all-cpt --output-dir outputs/eval_b300_base --profile b300 --generation-samples 300 --generation-batch-size 16 --resume --run-name eval-b300-base-300 --wandb-project aitf-sr-sft > logs/eval_b300_base.log 2>&1 < /dev/null &
```
Pantau log evaluasi baseline:
```bash
tail -F logs/eval_b300_base.log
```

4. **Gabungkan perbandingan Before vs After + Chart PNG langsung ke run W&B training:**
   Setelah `eval_b300` dan `eval_b300_base` sama-sama selesai, `src/compare_eval.py` menghitung delta seluruh metrik, merender `eval_comparison_chart.png` & `loss_curve.png` (bila `matplotlib` terpasang), dan menggabungkan `compare/*` (`0` -> `1`), `eval_comparison/*` tabel (`metrics`, `by_source_task`, `samples`), serta gambar chart ke run W&B training secara terparametrisasi (otomatis membaca `<run_dir>/wandb_run_id.txt` atau bisa dioverride via `--wandb-run-id`, `--wandb-project`, `--wandb-entity`).

   *(Opsional jika `matplotlib` belum ada di `.venv`, pasang dulu agar PNG chart ikut terbuat):*
```bash
.venv/bin/python -m pip install matplotlib
```
   Jalankan perbandingan & upload ke run W&B training yang sudah ada (ganti `--wandb-project` / `--run-dir` bila perlu; tanpa hardcode ID di kode):
```bash
.venv/bin/python -u src/run_hpc.py compare --before-dir outputs/eval_b300_base --after-dir outputs/eval_b300 --output-dir outputs/compare_b300 --run-dir outputs/runs/sft-mixed-tim2-tim5-b300 --wandb-project aitf-sr-sft
```

5. **Catatan penting untuk inference (`Transformers` / `vLLM` / `Gradio`):**
   - Model dilatih dengan `enable_thinking=False`, sehingga setiap panggilan `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` harus mempertahankan `enable_thinking=False`.
   - Untuk mode tutor/mentor (Tim 5), gunakan template system prompt dari [prompt_builder.py](src/prompt_builder.py) dan penanda `[EMOSI SISWA: ...]` pada pesan user bila tersedia; untuk generator JSON (Tim 2), sertakan `[SKEMA_KELUARAN]` sesuai format prompt.
   - Jika ingin menjalankan UI Gradio atau vLLM untuk inference interaktif, buat virtualenv terpisah (mis. `.venv-gradio` atau `.venv-eval`) setelah training/evaluasi selesai agar versi `transformers==5.18.0`, `trl==1.14.1`, dan `unsloth` di `.venv` tidak berubah.

---

### Langkah 9: Pembersihan Kredensial di HPC Pemerintah (Setelah Semua Selesai)

Setelah model final & backup terverifikasi di Hugging Face / Google Drive / W&B:

Hapus file kredensial proyek:
```bash
rm -f .env .rclone.conf
```
*(Opsional)* hapus cache sementara jika memakai scratch bersama:
```bash
rm -rf outputs/.hf_home
```

---

## 8. Troubleshooting Singkat

- **`ModuleNotFoundError: No module named 'huggingface_hub'` saat memanggil `hf_data_sync.py`:** Terjadi jika memakai `python3` sistem sebelum `.venv` dibuat/diaktifkan. Buat `.venv` lebih dahulu lewat `bash scripts/create_venv_hpc.sh`, lalu jalankan memakai `.venv/bin/python src/hf_data_sync.py download ...` (atau langsung jalankan `bash scripts/run_b300.sh` yang mengunduh dataset otomatis).
- **`[WARN/MISSING] unsloth: name 'auto_docstring' is not defined`:** Terjadi bila resolver PyPI men-downgrade `unsloth` ke rilis `2025.x` karena batas metadata terhadap `torch 2.15`, `transformers 5.18.0`, atau `datasets 5.x`. Pastikan memakai `requirements.txt` & `scripts/create_venv_hpc.sh` terbaru, atau perbaiki langsung di `.venv` yang sudah ada dengan `.venv/bin/python -m pip install json5 nest-asyncio structlog tyro` diikuti `.venv/bin/python -m pip install --no-deps --upgrade "unsloth>=2026.12.5" "unsloth-zoo>=2026.12.4"`.
- **`RuntimeError: Unsloth: Failed to load model ... aitf-ub-b2-2026/ub-sr-all-cpt is not a local folder ... If this is a private repository, make sure to pass a token`:** Terjadi karena `aitf-ub-b2-2026/ub-sr-all-cpt` adalah repo private organisasi `aitf-ub-b2-2026`, sedangkan fine-grained `HF_TOKEN` hanya diberi izin ke repo pribadi akun (sehingga smoke test `Qwen/Qwen3.5-0.8B` yang public bisa lolos, tetapi full run gagal). Edit fine-grained token di Hugging Face untuk menambahkan akses **Read** (dan **Write** bila push repo model ke org tersebut) pada org `aitf-ub-b2-2026`, perbarui `.env`, lalu verifikasi lewat `bash scripts/setup_env.sh`.
- **`BadRequestError: Private storage limit reached for org aitf-ub-b2-2026` saat `merge_and_push.py`:** Kuota private storage gratis org HF (`100 GB`) penuh. Tambahkan `--public` (dan `--upload-only` bila folder lokal `outputs/merged_b300_16bit` sudah terbentuk) untuk mempublikasikan repo tanpa merge ulang, atau bersihkan repo private lama org / upload ke akun HF pribadi / `rclone`. Jika repo sempat terbuat private dan token tidak memiliki izin ubah visibility, ubah ke **Public** lewat menu **Settings** repo di Hugging Face lalu jalankan ulang `--upload-only --public`.
- **`AuthenticationError: WANDB_API_KEY invalid: API key must have 40+ characters`:** Biasanya `WANDB_API_KEY` di `.env` atau environment shell terpotong saat copy-paste atau masih placeholder. Cek panjang key dengan `set -a`, `source .env`, `set +a`, lalu `printf "wandb_len=%s\n" "${#WANDB_API_KEY}"` di terminal, dan isi penuh key W&B (`>= 40` karakter) di `.env`.
- **Pretokenisasi lambat 1-by-1 (~10 examples/s) atau mencapai ~300k contoh:** Terjadi hanya jika memakai flag `--expand-turns` dengan per-row `chat_template_kwargs` yang menonaktifkan batch tokenization `unsloth_zoo`. Pipeline default sudah memakai mode `messages` (`64.068` percakapan, `assistant_only_loss=True`) plus `_pin_nothink_chat_template()` dan `_batch_token_lengths()` (`shard_size=25.000`).
- **Log evaluasi terlihat diam saat generasi atau kecepatan batch tiba-tiba turun:** Pada `batch_size=1` serial (`6,2 tok/s`), tidak ada progres per token dan output `tim2` hingga `3.454` token memakan waktu beberapa menit per sampel. Gunakan `--model outputs/merged_b300_16bit --generation-batch-size 16 --resume` agar progres `[EVAL_GEN]` tercetak tiap batch (`held_out_test_predictions.jsonl` di-flush tiap batch). Penurunan `tok/s` pada satu batch tertentu wajar bila di dalam batch statis itu terdapat satu sampel *straggler* yang menghasilkan ribuan token lebih panjang daripada baris lain di batch yang sama.
- **`Run ... sudah berjalan (PID=...)` / `lock ... masih dipegang proses lain`:** `run_b300.sh` memakai `flock` dan file `logs/<run_name>.pid` agar tidak ada dua proses training menimpa checkpoint yang sama. Cek proses aktif dengan `ps -fp $(cat logs/<run_name>.pid)` atau gunakan `--run-name` berbeda untuk eksperimen terpisah.
- **`ERROR: data/prepared/manifest.json tidak ditemukan`:** Pastikan `HF_PREPARED_REPO` terisi di `.env` (untuk auto-download saat `run_b300.sh`), atau transfer manual folder `data/prepared/` via `rsync` / `.venv/bin/python src/hf_data_sync.py download`.
- **OOM saat training / evaluasi:** Turunkan `--micro-bs` sambil menaikkan `--grad-acc` agar `effective batch size` tetap `32` (mis. `bash scripts/run_b300.sh --micro-bs 4 --grad-acc 8`), turunkan `--eval-bs 4`, atau kecilkan `--generation-batch-size` menjadi `8`.
- **`FLA` tidak tersedia di GPU uji non-B300:** Gunakan `bash scripts/run_smoke_small_gpu.sh` (sudah menyertakan `--allow-torch-attention`), jangan matikan requirement FLA untuk full training `b300`.
