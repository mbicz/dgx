# dgx

Live serving status and apples-to-apples community recipe benchmarks on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** connected by a direct dual-rail 200GbE ConnectX-7 RoCEv2 DAC cable.

I do not maintain custom inference recipes here. This repository tracks **what I run, why I run it, and how community recipes compare** on identical hardware under both synthetic ([`sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) and realistic agentic workloads.

## Current snapshot (2026-12-27)

- **Hardware / OS:** 2× ASUS GX10 (GB10 `sm_121`), Ubuntu 24.04 ARM64, kernel `7.0.0-1019-nvidia-64k`, NVIDIA driver `580.178.04` (CUDA `13.0`), `vm.watermark_boost_factor=0`, no GPU clock cap (`2,418–2,496 MHz` busy), dual-rail RoCEv2 (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID 3).
- **Serving:** [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) `v1.4.0` ([`e6f7652c`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/e6f7652cc5c463071b9a9103015c9864923e64f3), [TensorFold](https://github.com/ashhart/TensorFold) `1ce28b96`) with [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`), **unpruned 6/6 experts** (`PROFILE=quality` + bit-exact `ENGRAM_X8=1` / `ENGRAM_X8_TP=1`, `ENGRAM_OWN_PF=1`, `ENC_CQSP64_START=0`, `GM_GU2=1`, `GRAPHS_MAX=48`, `MHC_PF_FP8_COMM=1`), 512K context/pool in display carveout, vision on worker (`10 s` idle unload, data URLs only).
- **Measured live performance:** `6,547 tok/s` cold 128K raw (`6,697 tok/s` adj 32K), `7.65–7.92 s` real 45K doc cold prefill (`0.38–0.39 s` warm), **`18.95 s`** real 4-session concurrent workflow batch, `59.0 / 124.5 tok/s` SparkDash prose C1/C4, `67.8 / 130.5 tok/s` JSON C1/C4, `377K` needle `CORRECT` (`6,119 tok/s`), `22/22` vision ordering, `0` stream stalls >100 ms.

## Changelog & benchmarks (`changelog.d/`)

Each dated entry records a benchmark or serving decision and links to its full methodology and sanitized JSON receipts:

- [`changelog.d/2026-12-27-arcflash-v140-tuning-and-fused-glp.md`](changelog.d/2026-12-27-arcflash-v140-tuning-and-fused-glp.md) — ArcFlash `v1.4.0` live promotion (`VISION=1`), unpruned 6/6 hill-climb (`21.58 s → 18.95 s` real 4-session batch), and fused TP=2 GLP spec-3 steering port (`27/32` compliance, `19.72 s` batch, `39/39` `exact.py` up to 100K).
- [`changelog.d/2026-12-27-deepseek-v41-flash-1214-tp2.md`](changelog.d/2026-12-27-deepseek-v41-flash-1214-tp2.md) — Four-arm DeepSeek-V4.1-Flash-1214 TP2 comparison: Mia `v1.5.2`, Mia `v1.6.1`, ArcFlash `v1.4.0` Quality, and Majewski `ds41-fast` `v0.20.0` (CUDA 13.0, NVMe offload, `DS41_PAGE_KINDS=1`). ([Full report & data](benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md))

## Upstream repositories tracked

- **Engines & recipes:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold) · [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) · [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) · [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) · [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast)
- **Weights:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
- **Benchmarks:** [MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash) · [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench)

## Tooling & license

- [`scripts/sparkdash_replay.py`](scripts/sparkdash_replay.py) — Standalone replay client for pinned [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompts + warm exact-repeat checks.
- [MIT License](LICENSE) · [Third-Party Notices](NOTICE)
