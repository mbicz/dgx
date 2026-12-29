# dgx

Live serving status and apples-to-apples community recipe benchmarks on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** linked by a direct dual-rail 200GbE ConnectX-7 RoCEv2 DAC cable.

I do not maintain custom inference recipes here. This repository tracks **the current winning stack I run, why it wins, and how community recipes compare** on identical hardware under both synthetic ([`sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) and realistic agentic workloads.

## Current winner (2026-12-28)

**[`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1)** ([`36bad31b`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/36bad31b8f8447598755eded3dbd400ae613ef6d), 284 patches on [TensorFold](https://github.com/ashhart/TensorFold) `1ce28b96`, plus forward-ported lossless 12-bit `PACK12` from [`MiaAI-Lab#367`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/367) and in-process GB10 2 MiB VMM physical page-kind sorting adapted from [`knapcio/ds41-fast@v0.20.3`](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.3)) running [Mia EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`) with **unpruned `6/6` experts** and `VISION=1`.

| Layer | Active configuration |
|---|---|
| **Hardware & fabric** | 2× ASUS GX10 (GB10 `sm_121`, 128 GB unified RAM each), uncapped GPU clocks (`2,450–2,502 MHz` busy), dual-rail 200GbE RoCEv2 (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID 3) |
| **OS & driver** | Ubuntu 24.04 ARM64, kernel `7.0.0-1028-nvidia-64k` (`kho=off`), Canonical-signed NVIDIA driver `595.112.07`, `pytorch:26.07-py3` (`CUDA 13.3` runtime), [`spark-attic@v0.1.9`](https://github.com/bertholomus/spark-attic) (`2,044 MiB` `2MB` pages/node), `vm.watermark_boost_factor=0` |
| **Recipe & tuning** | `ArcFlash@v1.6.1` (`PROFILE=quality` unpruned `6/6` + bit-exact `ENGRAM_X8=1`, `ENGRAM_X8_TP=1`, `ENGRAM_OWN_PF=1`, `ENC_CQSP64_START=0`, `GM_GU2=1`, `GRAPHS_MAX=48`, `MHC_PF_FP8_COMM=1`, `TF_DSV41_PACK12=both`, `ROUTER_ROUND=0`, `TF_DSV41_PAGE_SORT=1`, native `PARALLEL=4` `CED_DEVICE=1`), `512K` context/pool in display carveout, vision on worker (`10 s` idle unload, data URLs only) |

### Measured live performance (`ArcFlash@v1.6.1` + `C4` + `PACK12` + `PAGE_SORT`)

| Metric | Result |
|---|---|
| **Real 4-session concurrent batch** | **`18.16 s`** (`12/12`; `4.91 s` warm-session `CED_DEVICE`) |
| **Real 45K doc prefill (cold / warm)** | **`7.40 s` / `0.360 s`** (`3/3`) |
| **`377K` needle prefill** | **`58.57 s`** (`6,438 tok/s`, `CORRECT`) |
| **SparkDash cold raw (32K / 128K)** | **`6,704 / 6,781 tok/s`** |
| **SparkDash decode (Prose C1 / C4)** | **`64.1 / 132.9 tok/s`** (`+3.1%` / `+4.4%` vs unsorted `PACK12`) |
| **SparkDash decode (JSON C1 / C4)** | **`73.2 / 140.5 tok/s`** (`+2.9%` / `+4.9%` vs unsorted `PACK12`) |
| **`bench.py` decode (`dec_c1` / `dec_x4`)** | **`57.7 / 144.4 tok/s`** (`+5.0%` / `+5.2%` vs unsorted `PACK12`) |
| **Streaming smoothness (`steady_c2` / `c4` / `tool_stream`)** | **`98.1–104.4 / 129.3–132.9 / 69.3–74.0 tok/s`** · `0` stalls `>100 ms` on steady streams |
| **Weight readback & bit-exactness** | `251–256 GB/s` median (`924 pure / 0 mixed`) · `22/22` vision ordering · `12/12` greedy parity |

## Repository layout

- [`CHANGELOG.md`](CHANGELOG.md) — Chronological record of serving changes, upgrades, and benchmark outcomes (including optional variants such as fused GLP).
- [`benchmarks/`](benchmarks/) — Full benchmark reports, methodology, and sanitized JSON receipts (one directory per dated study).
- [`scripts/sparkdash_replay.py`](scripts/sparkdash_replay.py) — Standalone replay client for pinned [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompts and warm exact-repeat checks.
- [`scripts/check_repo.py`](scripts/check_repo.py) — Deterministic conformance test enforcing the repository layout, winner-only README, changelog index, qualified `name@vX.Y.Z` versions, relative links, and public hygiene.

## Upstream repositories tracked

- **Engines & recipes:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold) · [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) · [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) · [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) · [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast) · [bertholomus/spark-attic](https://github.com/bertholomus/spark-attic)
- **Weights:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
- **Benchmarks:** [MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash) · [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench)

## License & notices

[MIT License](LICENSE) · [Third-Party Notices](NOTICE)
