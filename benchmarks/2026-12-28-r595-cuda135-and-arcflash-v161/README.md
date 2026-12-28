# 2026-12-28 — Host R595 (`595.112.07`), CUDA `13.3` vs `13.5`, and `ArcFlash@v1.6.1`

**Result:** Upgraded both Sparks from `580.178.04` / `7.0.0-1019-nvidia-64k` to Canonical-signed **R595 (`595.112.07`)** + **`7.0.0-1028-nvidia-64k`** with unmodified [`spark-attic@v0.1.9`](https://github.com/bertholomus/spark-attic), isolated the host-driver gain from the CUDA `13.5` userspace toolkit via two matched ABBA runs, and promoted [**`ArcFlash@v1.6.1`**](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`36bad31b8f`, native `PARALLEL=4` `CED_DEVICE` warm replay) on both the live unsteered lane (**`18.11 s`** 4-session real batch, **`58.57 s` / `6,438 tok/s`** `377K` needle) and the on-demand fused TP=2 GLP lane (**`18.55 s`** batch, **`59.27 s` / `6,362 tok/s`** `377K` needle).

## 1. R595 (`595.112.07`) + `7.0.0-1028-nvidia-64k` + `spark-attic 0.1.9`

- **Secure-Boot signed upgrade (zero DKMS):** Installed `linux-modules-nvidia-595-open-nvidia-64k-hwe-24.04` + `nvidia-driver-595-open` (`595.112.07-0ubuntu0.24.04.1`) on both nodes with `kho=off` and dual-rail 200GbE RoCEv2 preserved.
- **`spark-attic 0.1.9` compatibility:** Cross-compiled stock `rmshim.so` against [`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules) tag `595.112.07` (`d8257d95`). Zero source changes required: `attic-validate.sh` passed in `7 s` (head) and `6 s` (worker), lending `2,044 MiB` of `2MB` pages per node with `0` mismatches over `1,071,644,672` words.

## 2. Separating host driver (`580 → 595`) from CUDA toolkit (`13.3 → 13.5`)

On identical [`ArcFlash@v1.6.0`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.0) (`afce161d`) unpruned 6/6 `C4` flags (`PARALLEL=4`, `VISION=0`, `524K` pool, uncapped clocks `2,450–2,502 MHz`, `spark-attic@v0.1.9`):

| Stack (`ArcFlash@v1.6.0`, identical `C4` flags) | Driver API / NCCL / `cuBLASLt` | Boot 1 / 16-row verify (`draft`) | `bench.py` C1 / ×4 | SparkDash Prose C1 / C4 | SparkDash JSON C1 / C4 | SparkDash Cold Raw 8K / 32K / 128K | Real 45K Cold | Real 4-Session Batch | Post-boot `MemAvail` A / B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`580.178.04`** + `26.07-py3` (`CUDA 13.3`) | `13.3` / `2.30.7` / `13.6.0.2` | `22.71 / 70.53 ms` (`3.27`) | `54.0 / 134.1` | `60.6 / 124.9` | `72.1 / 132.2` | `5,350 / 6,496 / 6,708` | `7.50 s` | `18.65 s` | `6.7 / 8.1 GiB` |
| **`595.112.07`** + `26.07-py3` (`CUDA 13.3`, Run 1) | `13.3` / `2.30.7` / `13.6.0.2` | **`21.89 / 67.14 ms` (`3.10`)** | **`55.4–57.9 / 143.1–148.8`** | **`65.4 / 132.2`** | **`74.1 / 141.1`** | **`5,753 / 6,719 / 6,807`** | **`7.35 s`** | **`18.14 s`** | **`10.6 / 11.8 GiB`** |
| `595.112.07` + `nvcc 13.5.79` + `cuBLASLt 13.11` *(driver API mismatch)* | `13.3` (`610.43`) / `2.30.7` / `13.11.0.59` | `21.74 / 67.81 ms` (`3.31`) | `55.5 / 131.0` | `64.2 / 130.1` | `70.0 / 137.7` | `5,749 / 6,678 / 6,754` | — | `18.26–18.41 s` | `9.8 / 10.2 GiB` |
| `595.112.07` + `CUDA 13.3` (Run 2 control `A / B`) | `13.3` / `2.30.7` / `13.6.0.2` | **`21.89 / 67.14 ms` (`3.10`)** | `55.9 / 128.2–141.7` | `64.8 / 129.8` | `70.1 / 135.8` | `5,733 / 6,692 / 6,774` | `7.43 / 7.42 s` | **`18.27 / 18.29 s`** | `7.4–8.5 / 10.0–10.2 GiB` |
| `595.112.07` + **`CUDA 13.5` full** (`cuda-compat-13-5` `620.70.10` + `NCCL 2.32.7`) | `13.5` (`620.70`) / `2.32.7` / `13.11.0.59` | `22.12 / 68.68 ms` (**`3.07`**) | **`55.9 / 142.1`** | `62.8 / 130.0` | `70.3 / 135.3` | `5,694 / 6,678 / 6,754` | `7.41 s` | **`18.27 s`** | `9.5 / 10.0 GiB` |
| `595.112.07` + `CUDA 13.3` + `620.70.10` + `NCCL 2.32.7` | `13.5` (`620.70`) / `2.32.7` / `13.6.0.2` | `21.96 / 68.88 ms` (`3.14`) | `55.0 / 123.4` | `64.5 / 129.5` | `71.2 / 137.2` | `5,767 / 6,701 / 6,783` | `7.40 s` | `18.28 s` | `8.5 / 10.1 GiB` |

**Findings:**
- **Host R595 (`595.112.07`) + `7.0.0-1028-nvidia-64k` drove the full speedup:** `−4.8%` 16-row verify (`70.53 → 67.14 ms`), `−5.3%` draft pass (`3.27 → 3.10 ms`), `+5.8%–7.9%` SparkDash prose decode, `+7.5%` 8K cold prefill, `−2.7%` 4-session real workflow batch (`18.65 → 18.14 s`), and **`+3.7–3.9 GiB/node`** more post-boot `MemAvailable`.
- **Toolkit-only `CUDA 13.5` overlay inside `pytorch:26.07-py3` regressed decode** because `nvidia-container-runtime` prepends `/usr/local/cuda/compat/lib.real` (`libcuda.so.610.43.02`, CUDA `13.3` driver API) ahead of `LD_LIBRARY_PATH`, pairing `libcublasLt 13.11.0.59` (CUDA `13.5`) with a `13.3` driver API.
- **Full end-to-end `CUDA 13.5`** (replacing `/usr/local/cuda/compat/lib.real` with `cuda-compat-13-5` `620.70.10` + `libnccl2` `2.32.7+cuda13.5`, verified `cuDriverGetVersion=13050`) eliminated that mismatch (`draft pass 3.31 → 3.07 ms`, `dec_x4 131.0 → 142.1 tok/s`) and matched `CUDA 13.3` identically (`18.27 s` vs `18.27–18.29 s` batch4, `7.41 s` vs `7.42–7.43 s` cold 45K doc). Because `26.07-py3` already starts on `CUDA 13.3` (not `13.0`) and ArcFlash's hot path is memory-bandwidth-bound custom EXL3 kernels, production stays on plain audited `pytorch:26.07-py3` (`CUDA 13.3`) with no custom CUDA 13.5 overlay.

## 3. Live promotion: `ArcFlash@v1.6.1` (`36bad31b8f`) + native `PARALLEL=4` `CED_DEVICE`

[`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/36bad31b8f8447598755eded3dbd400ae613ef6d) adds `0284-ced-all-slots.patch`, enabling GPU-side `CED_DEVICE` warm cache replay (`ways=4 final=true compact=true chat=2`) across `PARALLEL=1..16` (previously restricted to `PARALLEL=1|8`).

Live validation on `595.112.07` + `7.0.0-1028-nvidia-64k` + `spark-attic@v0.1.9` with **`VISION=1` on worker** (`10 s` idle unload, data URLs only) and identical `C4` unpruned 6/6 flags:

| Live lane (`VISION=1`, `PARALLEL=4`, `512K` pool) | Real 4-session batch | Real 45K cold / warm | `377K` needle prefill | SparkDash Cold 32K / 128K raw | Vision ordering | Smoke / Tools |
|---|---:|---:|---:|---:|---|---|
| **Stock (`ArcFlash@v1.6.1` + `C4`, active default)** | **`18.11 s`** (`12/12`) | **`7.31 s` / `0.362 s`** (`3/3`) | **`58.57 s` (`6,438 tok/s`)**, `CORRECT` | **`6,731 / 6,799`** (`6,999` adj 32K) | **`22/22`** | `OK` / `OK` · `0` stalls >100 ms |
| **GLP (`ArcFlash@v1.6.1` + `C4` + fused TP=2 GLP, on-demand)** | **`18.55 s`** | `8.38 s` / `0.371 s` (`1/1`) | **`59.27 s` (`6,362 tok/s`)**, `CORRECT` | — | **`22/22`** | `OK` / `OK` · both ranks steered L1–30 |

For comparison against the prior live `ArcFlash@v1.4.0` baseline (`580.178.04`, `VISION=1`): real 4-session batch dropped from `21.58 s` (`ArcFlash@v1.4.0` stock) → `18.95 s` (`ArcFlash@v1.4.0` + `C4`) → **`18.11 s`** (`ArcFlash@v1.6.1` + `C4` on `595.112.07`), and `377K` needle prefill dropped from `64.94 s` (`5,753 tok/s`) → `61.62 s` (`6,119 tok/s`) → **`58.57 s` (`6,438 tok/s`)**.

Upstream note: opened [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#1](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/1) proposing checkpoint-aware `ENGRAM_X8=auto` + `ENGRAM_X8_TP=1` + `ENGRAM_OWN_PF=auto` inside `PROFILE=quality` for plain-BF16 `engram.wkv` checkpoints.
