# SFT SR (UB-SR-02 + UB-SR-05) Training Pipeline: NVIDIA B300 & Multi-GPU

Repositori terintegrasi untuk SFT campuran dataset **Tim 2** (`ub-sr-02-sft/final/all.jsonl`) dan **Tim 5** (`sft_final_tim5_emosiConv_clean.jsonl`), dirancang agar:
- Optimal di **HPC NVIDIA B300** (`288 GB` HBM3e), sekaligus bisa di-**smoke test di GPU kecil** (`small_gpu`, otomatis fallback `FP16` bila GPU belum mendukung `BF16`).
- Bisa diuji penuh alurnya di laptop tanpa GPU lewat **Local E2E Mock Test** memakai tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt` dan cuplikan data nyata.
- Menulis semua data & checkpoint ke **disk lokal NVMe** terlebih dahulu, lalu mencadangkan ke **Google Drive (`rclone`)** + **W&B Artifacts** (fixed online via `src/config.py`) + **HF Mirror** (opsional) dengan verifikasi dan rotasi maksimal **5 checkpoint** (`1 best eval_loss + 4 terbaru`).

---

## 1. Struktur Repositori

```text
train-sft-sr/
├── .env.example                 # Template token HF, W&B, dan RCLONE_REMOTE_DEST
├── .gitignore                   # Abaikan *.jsonl, *.jsonl.gz, tokenized_cache/, outputs/, logs/, .env
├── requirements.txt             # Dependensi HPC (unsloth, fla, transformers 5.18, trl 1.14.1, peft, wandb, dll.)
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
│   ├── train.py                 # Pretokenize (--pretokenize-only), training, W&B resume, & artifact sync
│   ├── evaluate.py              # Evaluasi held-out test split (ROUGE, BLEU, JSON schema, judging MAE, BERTScore)
│   ├── merge_and_push.py        # Merge LoRA adapter ke 16-bit & upload opsional ke HF / rclone
│   ├── mock_runtime.py          # Runtime mock GPU CPU-only untuk E2E unittest & smoke mock live
│   └── run_hpc.py               # CLI terpadu untuk seluruh tahap
├── scripts/
│   ├── create_venv_hpc.sh       # Buat .venv terisolasi + install deps + daftarkan kernel JupyterLab
│   ├── setup_env.sh             # Preflight check PyTorch, CUDA/BF16, Unsloth, FLA, rclone, HF, W&B
│   ├── run_smoke_mock_live.py   # Smoke test lokal verbose tanpa GPU (W&B grafik/artifact + HF + resume nyata)
│   ├── run_smoke_small_gpu.sh   # Smoke test nyata GPU kecil (Qwen/Qwen3.5-0.8B, 10 step, subset kecil)
│   ├── run_b300.sh              # Launcher B300 (pretokenize -> train/auto-resume -> rclone flush on exit)
│   └── sync_rclone.sh           # Helper manual push/pull/status via rclone
└── tests/                       # 34 unit test & E2E mock test (jalan di laptop dalam ~7 detik)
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
  • Tahap 1 (--pretokenize-only): bangun Arrow cache ke NVMe lokal (dataset_num_proc=16) + tanda .complete
  • Tahap 2 (train.py): BF16, adamw_torch_fused, micro_bs=8 x grad_acc=4 (eff_bs=32, 9.274 step), eval_bs=8
  • Tiap 50 step: simpan lokal -> rclone Drive -> W&B Artifacts -> (opsional HF Mirror)
  • Tiap 180 detik (background): sync log & wandb_run_id.txt ke Drive
  • Jika job mati / pindah node: jalankan lagi bash scripts/run_b300.sh -> auto --resume

        │
        ▼
[5. EVALUASI HELD-OUT TEST, MERGE 16-BIT, & BERSIHKAN KREDENSIAL]
  • python3 src/run_hpc.py evaluate --profile b300 ... (2.110 percakapan test)
  • python3 src/run_hpc.py merge --profile b300 ... (merge adapter ke 16-bit & push opsional)
  • Di HPC pemerintah: hapus .env / .rclone.conf sementara setelah sync terverifikasi
```

---

## 4. Mode Pengujian: Local E2E Mock Test vs Real GPU Smoke Test

Pipeline ini mendukung **2 level pengujian** sebelum full run B300:

### A. Local E2E Mock Test & Live Mock Smoke di Laptop (Tanpa GPU / Tanpa Install CUDA)
Disediakan di [tests/test_local_e2e_mock.py](tests/test_local_e2e_mock.py) (offline) dan [scripts/run_smoke_mock_live.py](scripts/run_smoke_mock_live.py) (online ke W&B & HF nyata tanpa perlu download PyTorch CUDA `2,7 GB`):

```bash
# 1. Offline unittest lengkap (tanpa jaringan/kredensial):
python3 -m unittest discover -s tests -v

# 2. Live verbose smoke mock di laptop (butuh .env: push nyata ke HF Mirror & grafik/Artifact W&B + uji resume):
uv pip install --python .venv/bin/python wandb rouge-score sacrebleu transformers==5.18.0 huggingface-hub jinja2
.venv/bin/python -u scripts/run_smoke_mock_live.py
```

**Kegunaan & yang benar-benar diuji tanpa mock:**
- Memvalidasi SHA-256 `manifest.json` dan membaca cuplikan data nyata dari `data/prepared/` (default `16` train / `8` val / `4` test seimbang antar-task).
- Menjalankan `iter_examples()` memakai **tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt`** dan membuktikan tidak ada error `chat_template` / batas token.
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
  ```bash
  # Smoke test default (otomatis W&B online ke aitf-sr5-sft-smoke):
  bash scripts/run_smoke_small_gpu.sh

  # Contoh smoke test langsung di HPC A100:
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
[A] TIAP 50 STEP (on_save)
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

## 7. Tata Cara Lengkap Dari Awal Sampai Akhir (HPC A100 Smoke Test & HPC B300)

Panduan ini bisa diikuti berurutan dari nol untuk mencoba **smoke test di HPC A100** terlebih dahulu lalu lanjut ke **full training di HPC B300** (termasuk HPC milik pemerintah tanpa `wandb login`/`hf auth login` di `$HOME`).

---

### Langkah 1: Clone Repositori & Pindahkan Dataset `data/prepared/` (`431 MB`)

1. **Di HPC**, clone repositori terlebih dahulu:
   ```bash
   git clone https://github.com/alberdjuniawan/train-sft-sr.git
   cd train-sft-sr
   ```
2. **Transfer `data/prepared/`** (karena `.gitignore` mengecualikan file `.jsonl.gz` dari Git, pilih salah satu cara berikut):
   - **Opsi A (`rsync` langsung dari laptop, paling cepat):**
     Jalankan dari dalam folder repo **laptop**:
     ```bash
     rsync -avP data/prepared/ user@hpc:/path/ke/train-sft-sr/data/prepared/
     ```
   - **Opsi B (via repo dataset private Hugging Face):**
     Di **laptop** (sekali saja):
     ```bash
     export HF_TOKEN="hf_xxxxxxxxxxxxxxxxx"
     python3 src/hf_data_sync.py upload \
       --prepared-dir data/prepared \
       --repo <org_atau_user>/<repo_prepared>
     ```
     Lalu di **HPC** (pakai login CLI `hf` yang sudah ada, atau `export HF_TOKEN=...` dulu):
     ```bash
     python3 src/hf_data_sync.py download \
       --repo <org_atau_user>/<repo_prepared> \
       --output-dir data/prepared
     ```
3. Pastikan file dataset siap:
   ```bash
   ls -lh data/prepared/manifest.json data/prepared/*.jsonl.gz
   ```

---

### Langkah 2: Buat `.venv` Terisolasi (+ Opsional Kernel JupyterLab)

Di dalam folder `train-sft-sr`:

```bash
# Pilihan 1 (umum): venv baru + install PyTorch & requirements.txt + daftarkan kernel Jupyter
bash scripts/create_venv_hpc.sh

# Pilihan 2 (container HPC yang sudah punya PyTorch/CUDA bawaan):
# bash scripts/create_venv_hpc.sh --system-torch

# Tambahkan --no-kernel jika hanya run lewat terminal / sbatch tanpa Jupyter:
# bash scripts/create_venv_hpc.sh --no-kernel
```

> **Catatan:** Jika HPC menyediakan mirror wheel PyTorch CUDA tertentu, export `TORCH_INDEX_URL=...` sebelum menjalankan `create_venv_hpc.sh`.

Aktifkan `.venv` untuk sesi terminal saat ini:
```bash
source .venv/bin/activate
```

---

### Langkah 3: Kredensial HF & W&B (Pilih Sesuai Lingkungan HPC)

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
  export WANDB_API_KEY="xxxxxxxxxxxxxxxxx"
  export RCLONE_REMOTE_DEST="gdrive:AITF_B300_SFT"   # opsional jika backup Drive aktif

  # Opsional: isolasi cache model HF & config rclone ke folder kerja agar $HOME bersih:
  export HF_HOME="$PWD/outputs/.hf_home"
  ```
- **Sub-opsi B2 (pakai `.env` lokal berizin ketat `chmod 600`):**
  ```bash
  cp .env.example .env
  chmod 600 .env
  # Buka .env lalu uncomment & isi HF_TOKEN, WANDB_API_KEY, dan RCLONE_REMOTE_DEST (jika pakai Drive)
  ```
- **Penting untuk akun W&B saat pakai env var:**
  - Jika `WANDB_API_KEY` berasal dari **CoreWeave Forge** (`https://forge.coreweave.com/wandb`), cukup isi `WANDB_API_KEY` saja (default di `src/config.py` sudah `https://api.forge.coreweave.com` + entity `nevadakenzie-brawijaya-university`).
  - Jika `WANDB_API_KEY` berasal dari **`wandb.ai` biasa** (bukan Forge), tambahkan juga:
    ```bash
    export WANDB_BASE_URL="https://api.wandb.ai"
    export WANDB_ENTITY="<username_atau_team_wandb_kamu>"
    ```
  - Jika menjalankan `python3 src/hf_data_sync.py` secara terpisah dan memakai `.env`, jalankan `set -a; source .env; set +a` terlebih dahulu.

---

### Langkah 4: Setup `rclone` Google Drive Headless (Opsional untuk Smoke, Sangat Disarankan untuk B300)

Lewati langkah ini jika sementara hanya ingin menguji **smoke test + grafik W&B** di A100 dulu. Untuk full run B300 agar checkpoint aman dari node preempt/putus:

1. Install `rclone` ke user space jika belum terpasang (tanpa `sudo`):
   ```bash
   mkdir -p ~/.local/bin
   curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
   unzip -j /tmp/rclone.zip '*/rclone' -d ~/.local/bin/ && chmod +x ~/.local/bin/rclone
   export PATH="$HOME/.local/bin:$PATH"
   ```
2. *(Opsional khusus HPC pemerintah agar token Drive tidak masuk `~/.config/rclone/rclone.conf`)*: arahkan lokasi config ke folder proyek yang gampang dihapus setelah selesai:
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
   rclone mkdir gdrive:AITF_B300_SFT && rclone lsd gdrive:AITF_B300_SFT
   # Lalu set di shell atau .env:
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
- `HF auth: OK (...)` dan `W&B auth: OK (...)`.

---

### Langkah 6: Jalankan Smoke Test Nyata di HPC A100 (Cek Pipeline + Grafik W&B)

Untuk menguji pipeline penuh secara cepat di **HPC A100** (`Qwen/Qwen3.5-0.8B`, `16` train / `8` val seimbang antar-task, `10` optimizer step, `eval_steps=5`, tidak merusak cache full training B300):

```bash
bash scripts/run_smoke_small_gpu.sh --profile a100
```

Variasi lain yang sering dipakai:
```bash
# GPU lebih kecil (T4 / L4 / V100):
bash scripts/run_smoke_small_gpu.sh

# Smoke test A100 sekaligus menguji backup rclone ke Google Drive:
RCLONE_REMOTE_DEST=gdrive:AITF_SMOKE bash scripts/run_smoke_small_gpu.sh --profile a100

# Override jumlah step/sampel jika ingin melihat kurva lebih panjang di W&B:
bash scripts/run_smoke_small_gpu.sh --profile a100 --max-train-records 32 --max-steps 20 --max-length 8192
```

**Checklist verifikasi setelah smoke test selesai:**
1. **Log terminal / `logs/smoke-a100-*.log`:** pastikan muncul `Reuse cache` / `Tokenizing shard`, mask `assistant_only_loss` valid, penyimpanan `checkpoint-5` & `checkpoint-10`, lalu `Training selesai`.
2. **Output lokal `outputs/smoke/<run_name>/`:** pastikan terbentuk `checkpoints/checkpoint-5`, `checkpoints/checkpoint-10`, `best_adapter/`, `validation_metrics.json`, `validation_generation_samples.jsonl`, dan `wandb_run_id.txt`.
3. **Dashboard W&B (project `aitf-sr5-sft-smoke`):** pastikan grafik `train/loss`, `eval/loss`, `train/learning_rate`, `train/grad_norm`, metrik `validation_generation/*`, serta tab **Artifacts** (`ckpt-<run_name>-5`, `ckpt-<run_name>-10`) muncul online.
4. *(Opsional uji resume sebelum sewa B300)*: jalankan lagi `src/train.py` dengan `--run-name <run_name_smoke_tadi> --resume` setelah menghapus sebagian checkpoint lokal untuk membuktikan auto-recovery W&B / `rclone` berjalan.

---

### Langkah 7: Full Training & Auto-Resume di HPC B300

Setelah smoke test lulus dan kamu sudah masuk di node **B300**:

1. Pastikan dataset `data/prepared/`, `.venv`, kredensial env (`HF_TOKEN`, `WANDB_API_KEY`), dan `RCLONE_REMOTE_DEST` (bila backup Drive aktif) sudah siap lewat `bash scripts/setup_env.sh`.
2. Jalankan full training:
   ```bash
   # Opsi 1: Mode background (pakai nohup + flock lock, aman jika SSH terputus)
   bash scripts/run_b300.sh
   tail -F logs/sft-mixed-tim2-tim5-b300.log

   # Opsi 2: Mode foreground (untuk dijalankan di dalam job script sbatch SLURM)
   bash scripts/run_b300.sh --fg
   ```
3. **Yang berjalan otomatis di dalam `run_b300.sh`:**
   - **Tahap 1 (`--pretokenize-only`):** memverifikasi checksum `manifest.json` lalu membangun Arrow `tokenized_cache/` ke disk lokal (`dataset_num_proc=16`, tanpa memotong 1 token pun pada `max_length=12288`). Jika cache lengkap sudah ada (mis. dari laptop atau run sebelumnya), tahap ini langsung *reuse*.
   - **Tahap 2 (`train.py`):** training `aitf-ub-b2-2026/ub-sr-all-cpt` (`BF16`, `adamw_torch_fused`, `micro_bs=8`, `grad_acc=4`, eff. `32`, `9.274` step, `lora_r=32`, `lora_alpha=45`, `lr=4e-5`), mengirim metrik & checkpoint Artifacts ke project W&B **`aitf-sr5-sft`**, sync checkpoint ke `rclone` tiap `50` step, sync log berkala tiap `180` detik, dan flush log + metadata saat proses berhenti.
4. **Jika job mati atau pindah node B300 (`--resume` otomatis):**
   - Di node yang sama: jalankan ulang `bash scripts/run_b300.sh` (atau `bash scripts/run_b300.sh --fg`). Skrip mendeteksi checkpoint di lokal atau di `RCLONE_REMOTE_DEST` dan otomatis menambahkan `--resume` serta menyambung ID run W&B yang sama.
   - Cek status backup manual kapan saja lewat:
     ```bash
     bash scripts/sync_rclone.sh status
     # Manual tarik/dorong jika pindah node baru tanpa state lokal:
     # bash scripts/sync_rclone.sh pull
     ```

---

### Langkah 8: Evaluasi Held-Out Test & Merge Model 16-Bit

Setelah full training selesai (`outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter` terbentuk):

```bash
# 1. Evaluasi pada 2.110 percakapan held-out test (metrik generation + schema + judging + BERTScore + log ke W&B)
.venv/bin/python src/run_hpc.py evaluate \
  --prepared-dir data/prepared \
  --adapter outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter \
  --output-dir outputs/eval_b300 \
  --profile b300

# 2. Merge LoRA adapter menjadi model 16-bit penuh & push opsional ke HF / rclone (otomatis baca RCLONE_REMOTE_DEST bila diset)
.venv/bin/python src/run_hpc.py merge \
  --adapter outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter \
  --output-dir outputs/merged_b300_16bit \
  --profile b300 \
  --push-repo <org_atau_user>/<nama_model_akhir>
```

---

### Langkah 9: Pembersihan Kredensial di HPC Pemerintah (Setelah Semua Selesai)

Setelah model final & backup terverifikasi di Hugging Face / Google Drive / W&B:

```bash
rm -f .env .rclone.conf
# Opsional: hapus cache sementara jika memakai scratch bersama
# rm -rf outputs/.hf_home
```
