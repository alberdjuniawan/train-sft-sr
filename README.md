# UB-SR-05 SFT Training Pipeline: NVIDIA B300 & Multi-GPU

Repositori terintegrasi untuk SFT campuran dataset **Tim 2** (`ub-sr-02-sft/final/all.jsonl`) dan **Tim 5** (`sft_final_tim5_emosiConv_clean.jsonl`), dirancang agar:
- Optimal di **HPC NVIDIA B300** (`288 GB` HBM3e), sekaligus bisa di-**smoke test di GPU kecil** (`small_gpu`, otomatis fallback `FP16` bila GPU belum mendukung `BF16`).
- Bisa diuji penuh alurnya di laptop tanpa GPU lewat **Local E2E Mock Test** memakai tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt` dan cuplikan data nyata.
- Menulis semua data & checkpoint ke **disk lokal NVMe** terlebih dahulu, lalu mencadangkan ke **Google Drive (`rclone`)** + **W&B Artifacts** (otomatis saat online) + **HF Mirror** (opsional) dengan verifikasi dan rotasi maksimal **5 checkpoint** (`1 best eval_loss + 4 terbaru`).

---

## 1. Struktur Repositori

```text
ub-sr-05-b300-sft/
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
│   └── run_hpc.py               # CLI terpadu untuk seluruh tahap
├── scripts/
│   ├── create_venv_hpc.sh       # Buat .venv terisolasi + install deps + daftarkan kernel JupyterLab
│   ├── setup_env.sh             # Preflight check PyTorch, CUDA/BF16, Unsloth, FLA, rclone, HF, W&B
│   ├── run_smoke_small_gpu.sh   # Smoke test nyata GPU kecil (Qwen/Qwen3.5-0.8B, 10 step, subset kecil)
│   ├── run_b300.sh              # Launcher B300 (pretokenize -> train/auto-resume -> rclone flush on exit)
│   └── sync_rclone.sh           # Helper manual push/pull/status via rclone
└── tests/                       # 22 unit test & E2E mock test (jalan di laptop dalam ~4 detik)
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
  • Kredensial: pakai login CLI yang sudah ada (`wandb login` + `hf auth login`) atau isi `.env` opsional
  • Buat .venv + kernel: bash scripts/create_venv_hpc.sh
  • Setup rclone Drive + cek: bash scripts/setup_env.sh

        │
        ▼
[3. SMOKE TEST NYATA DI GPU KECIL (OPSIONAL SEBELUM B300)]
  • bash scripts/run_smoke_small_gpu.sh
  • Pakai Qwen/Qwen3.5-0.8B pada subset kecil (16 train / 8 val, 10 step)

        │
        ▼
[4. FULL TRAINING DI B300: bash scripts/run_b300.sh]
  • Tahap 1 (--pretokenize-only): bangun Arrow cache ke NVMe lokal (dataset_num_proc=16) + tanda .complete
  • Tahap 2 (train.py): BF16, adamw_torch_fused, micro_bs=8 x grad_acc=1 (eff_bs=8), eval_bs=8
  • Tiap 100 step: simpan lokal -> rclone Drive -> W&B Artifacts -> (opsional HF Mirror)
  • Tiap 180 detik (background): sync log & wandb_run_id.txt ke Drive
  • Jika job mati / pindah node: jalankan lagi bash scripts/run_b300.sh -> auto --resume

        │
        ▼
[5. EVALUASI HELD-OUT TEST & MERGE 16-BIT]
  • python3 src/run_hpc.py evaluate --profile b300 ... (2.110 percakapan test)
  • python3 src/run_hpc.py merge --profile b300 ... (merge adapter ke 16-bit & push opsional)
```

---

## 4. Mode Pengujian: Local E2E Mock Test vs Real GPU Smoke Test

Pipeline ini mendukung **2 level pengujian** sebelum full run B300:

### A. Local E2E Mock Test di Laptop (Tanpa GPU / Tanpa Install CUDA)
Disediakan di [tests/test_local_e2e_mock.py](tests/test_local_e2e_mock.py) dan seluruh suite `tests/`:

```bash
python3 -m unittest discover -s tests -v
# Atau khusus E2E mock:
python3 -m unittest tests/test_local_e2e_mock.py -v
```

**Kegunaan & yang benar-benar diuji tanpa mock:**
- Memvalidasi SHA-256 `manifest.json` dan membaca cuplikan data nyata dari `data/prepared/` (`12` train = `61` target assistant, `6` validation = `30` target assistant).
- Menjalankan `iter_examples()` memakai **tokenizer asli `aitf-ub-b2-2026/ub-sr-all-cpt`** dan membuktikan tidak ada error `chat_template` / batas token.
- Menjalankan orkestrasi penuh `train.main()` untuk 3 tahap berturut-turut:
  1. `--pretokenize-only` → membangun shard cache dan marker `.complete`.
  2. Training awal → reuse cache, menyimpan `checkpoint-5` & `checkpoint-10`, melakukan rotasi lokal, sinkronisasi ke remote `rclone` tiruan, dan mencatat `COMMITTED` di W&B Artifact tiruan.
  3. Simulasi pindah node (menghapus direktori run lokal) lalu `--resume` → memulihkan `wandb_run_id.txt`, menyambung run W&B yang sama (`resume="allow"`), dan me-stage ulang `checkpoint-10` + `checkpoint-5`.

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
| `b300` | `aitf-ub-b2-2026/ub-sr-all-cpt` | BF16 wajib | `8 × 1` (eff. `8`) | `8` | `adamw_torch_fused` | Wajib | `min(16, cpu)` |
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
     └─ HF Mirror (opsional jika HF_MIRROR_REPOS & HF_TOKEN diisi)
          └─ upload_folder -> cek list_repo_tree -> MANIFEST.json -> pangkas maks 5

[B] BACKGROUND & SHUTDOWN
  • PeriodicRcloneLogSync tiap 180 detik (RCLONE_LOG_INTERVAL) sync log & wandb_run_id.txt ke Drive.
  • Saat selesai / kena SIGINT/SIGTERM: flush akhir log, wandb_run_id.txt, metrik, & best_adapter/.

[C] SAAT --resume (Lokal atau Pindah Node Baru)
  1. Pulihkan wandb_run_id.txt dari Drive (bila hilang lokal) -> sambung run W&B yang sama.
  2. Pindai checkpoint lengkap lintas Lokal, rclone Drive, HF Mirror, & W&B Artifacts.
  3. Ambil global_step tertinggi (tie-break: local > drive > rclone > hf > wandb).
  4. Ikut unduh best_model_checkpoint jika berbeda step & tulis ulang path-nya ke lokal.
```

---

## 7. Tata Cara Lengkap Menjalankan di HPC

### Langkah 1: Transfer Kode & Dataset `data/prepared/` ke HPC
- **Opsi 1 (`rsync` langsung dari laptop, paling cepat untuk 431 MB `data/prepared/`):**
  ```bash
  rsync -avP --exclude='.git' --exclude='outputs' --exclude='logs' \
    ub-sr-05-b300-sft/ user@hpc:/path/to/ub-sr-05-b300-sft/
  ```
- **Opsi 2 (`git clone` dari GitHub + HF dataset repo):**
  ```bash
  # Di laptop (setelah export HF_TOKEN):
  python3 src/hf_data_sync.py upload --prepared-dir data/prepared --repo <org_atau_user>/<repo_prepared>

  # Di HPC:
  git clone https://github.com/alberdjuniawan/train-sft-sr.git
  cd train-sft-sr
  python3 src/hf_data_sync.py download --repo <org_atau_user>/<repo_prepared> --output-dir data/prepared
  ```

### Langkah 2: Setup `.venv`, Kernel Jupyter, & Kredensial (Opsional `.env`)
```bash
cd train-sft-sr
# Jika di HPC belum `hf auth login` / `wandb login`, atau ingin set RCLONE_REMOTE_DEST:
# cp .env.example .env

# Buat .venv terisolasi + install dependencies + daftar kernel JupyterLab:
bash scripts/create_venv_hpc.sh
# Opsional:
#   --system-torch : warisi torch/CUDA bawaan container HPC
#   --no-kernel    : hanya buat .venv tanpa daftarkan kernel Jupyter
```

### Langkah 3: Setup `rclone` Google Drive di HPC (Headless)
1. Jika `rclone` belum ada di HPC (tanpa `sudo`):
   ```bash
   mkdir -p ~/.local/bin
   curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
   unzip -j /tmp/rclone.zip '*/rclone' -d ~/.local/bin/ && chmod +x ~/.local/bin/rclone
   export PATH="$HOME/.local/bin:$PATH"
   ```
2. Di laptop, jalankan `rclone authorize "drive"` lalu salin token JSON yang tercetak.
3. Di HPC, jalankan `rclone config` → `n` → nama `gdrive` → pilih `drive` → kosongkan client id/secret → scope `1` → browser auto-auth pilih **`n`** → paste token JSON → simpan.
4. Uji koneksi dan tulis ke `.env`:
   ```bash
   rclone mkdir gdrive:AITF_B300_SFT && rclone lsd gdrive:AITF_B300_SFT
   # Lalu di .env isi: RCLONE_REMOTE_DEST=gdrive:AITF_B300_SFT
   ```

### Langkah 4: Preflight & Smoke Test
```bash
bash scripts/setup_env.sh
bash scripts/run_smoke_small_gpu.sh
```

### Langkah 5: Full Training & Resume di B300
```bash
# Mode background (nohup + flock lock):
bash scripts/run_b300.sh
tail -F logs/sft-mixed-tim2-tim5-b300.log

# Mode foreground (cocok untuk sbatch SLURM):
bash scripts/run_b300.sh --fg
```
- Untuk cek status sync manual via `rclone`: `bash scripts/sync_rclone.sh status` (atau `push` / `pull`).

### Langkah 6: Evaluasi Held-Out Test & Merge 16-bit
```bash
.venv/bin/python src/run_hpc.py evaluate \
  --prepared-dir data/prepared \
  --adapter outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter \
  --output-dir outputs/eval_b300 \
  --profile b300

.venv/bin/python src/run_hpc.py merge \
  --adapter outputs/runs/sft-mixed-tim2-tim5-b300/best_adapter \
  --output-dir outputs/merged_b300_16bit \
  --profile b300 \
  --push-repo <org_atau_user>/<nama_model_akhir>
```
