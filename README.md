# dgx

Live serving status and apples-to-apples community recipe benchmarks on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** connected by a direct dual-rail 200GbE ConnectX-7 RoCEv2 DAC cable.

I do not maintain custom inference recipes here. This repository tracks **what I run, why I run it, and how community recipes compare** on identical hardware under both synthetic ([`sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) and realistic agentic workloads.

## Current snapshot (2026-12-27)

- **Hardware / OS:** 2× ASUS GX10 (GB10 `sm_121`), Ubuntu 24.04 ARM64, kernel `7.0.0-1019-nvidia-64k`, NVIDIA driver `580.178.04` (CUDA `13.0`), `vm.watermark_boost_factor=0`, no GPU clock cap (`2,431–2,483 MHz` busy), dual-rail RoCEv2 (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID 3).
- **Live now:** [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) `v1.5.2` ([`f8a36308`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/commit/f8a363081c04248f061b7432c17afa0036156c00)) with [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`), vision on.
- **Latest benchmark winner (next planned cutover):** [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) `v1.4.0` **Quality** (unpruned 6/6 experts, same EXL3 `2.92 bpw` weights) — `5,576 tok/s` (`8.14 s`) real 45K doc prefill, `21.72 s` 4-session real workflow batch, `18/18` strict tool accuracy, `0` NVMe offload wear. Pending vision-on validation before replacing `v1.5.2`.

## Changelog & benchmarks (`changelog.d/`)

Each dated entry records a benchmark or serving decision and links to its full methodology and sanitized JSON receipts:

- [`changelog.d/2026-12-27-deepseek-v41-flash-1214-tp2.md`](changelog.d/2026-12-27-deepseek-v41-flash-1214-tp2.md) — Four-arm DeepSeek-V4.1-Flash-1214 TP2 comparison: Mia `v1.5.2`, Mia `v1.6.1`, ArcFlash `v1.4.0` Quality, and Majewski `ds41-fast` `v0.20.0` (CUDA 13.0, NVMe offload, `DS41_PAGE_KINDS=1`). ([Full report & data](benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md))

## Upstream repositories tracked

- **Engines & recipes:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold) · [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) · [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) · [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) · [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast)
- **Weights:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
- **Benchmarks:** [MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash) · [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench)

## Tooling & license

- [`scripts/sparkdash_replay.py`](scripts/sparkdash_replay.py) — Standalone replay client for pinned [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) prompts + warm exact-repeat checks.
- [MIT License](LICENSE) · [Third-Party Notices](NOTICE)
