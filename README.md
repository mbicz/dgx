# dgx

Live serving status and apples-to-apples community recipe benchmarks on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** linked by a direct dual-rail 200GbE ConnectX-7 RoCEv2 DAC cable.

I do not maintain custom inference recipes here. This repository tracks **the current winning stack I run, why it wins, and how community recipes compare** on identical hardware under both synthetic ([`sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) and realistic agentic workloads.

## Current winner (2026-12-31)

**[`ArcFlash@v1.7.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.7.1)** ([`08dfe060`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/08dfe06008312e81c38c59225e20d8987f677ff9), 314 upstream patches on [TensorFold](https://github.com/ashhart/TensorFold) `1ce28b96`, carrying the merged PACK12, GB10 page-sort, and full-vocab DSpark Markov work plus draft selection, copy drafting, L2 scheduling, and DSML tool-call fixes; GX10 launch hardening and optional GLP steering disabled with `GLP=0`) running [Mia EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`) with **unpruned `6/6` experts** and `VISION=1`.

| Layer | Active configuration |
|---|---|
| **Hardware & fabric** | 2× ASUS GX10 (GB10 `sm_121`, 128 GB unified RAM each), uncapped GPU clocks (`2,450–2,502 MHz` busy), dual-rail 200GbE RoCEv2 (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID 3) |
| **OS & driver** | Ubuntu 24.04 ARM64, kernel `7.0.0-1028-nvidia-64k` (`kho=off`), Canonical-signed NVIDIA driver `595.112.07`, `pytorch:26.07-py3` (`CUDA 13.3` runtime), [`spark-attic@v0.1.9`](https://github.com/bertholomus/spark-attic) (`2,044 MiB` `2MB` pages/node), `vm.watermark_boost_factor=0` |
| **Recipe & tuning** | `ArcFlash@v1.7.1` (`PROFILE=quality` unpruned `6/6` + `ENGRAM_X8=1`, `ENGRAM_X8_TP=1`, `ENGRAM_OWN_PF=1`, `ENC_CQSP64_START=0`, `GM_GU2=1`, `GRAPHS_MAX=32`, `MHC_PF_FP8_COMM=1`, native `PACK12=both`, `PAGE_SORT=1`, `DRAFT_FULL_MARKOV=1`, `DRAFT_TOPK=1`, `CHOOSE=par`, L2 prefetch `6/10.75/12 MiB` at `200 GB/s`, `L2PF_O_LATE=1`, `REINDEX_FIRST=1`, `BUS_PIECES=4`, `BUS_LEAD_US=18`, native `PARALLEL=4` `CED_DEVICE=1`), `512K` context/pool in display carveout, `32 GiB` session spill, vision on worker (`5 s` idle unload, data URLs only), memory headroom (`MEMGUARD_HOLD_S=10`, `FLOOR_HARD_GIB=1.8`, `PF_WS_FLOOR_GIB=2.0`, `GRAPH_FLOOR_GIB=4.0`, `SESSION_RESIDENT_GIB=0.25`, `MEMGUARD_GIB=1.5`) |

> **Stability & coverage:** live promotion activation completed in ~92 s with `391` on engine, modeld and LiteLLM, a declared-tool schema round trip, and the worker-vision fixture passing. Rank 0 logged CQSP-64 unavailable outside the memory budget and the 2,048-row prefill fallback; rank 1 logged the prefill workspace warning; worst serving reserve was `4.32 / 3.67 GiB` against a `1.8 GiB` hard floor. The 96K single-writer comparison and reverse-order BAAB repeat remain pending. Parser caveat: `0309` fixes well-formed DSML calls to undeclared tools, but malformed raw DSML still leaked in `12/12` probes with `tools` omitted or empty; declared-tool and `tool_choice:none` requests passed.

### Measured live performance (`ArcFlash@v1.7.1` quality, `GLP=0`)

| Metric | Result |
|---|---|
| **Matched C1 prose ABBA screen (boot medians, two starts per arm)** | **`63.58` vs `62.47 tok/s`** mean (`+1.78%`; stock spread `0.36%`, candidate spread `0.55%`; `6/6` token hashes matched) |
| **Matched C4 concurrent aggregate ABBA screen (two starts per arm)** | **`151.27` vs `148.90 tok/s`** (`+1.59%`; stock spread `0.51%`, candidate spread `0.01%`; `120/120` timed requests completed; `1/24` candidate C4 variant absent from both controls) |
| **Live promotion activation** | **`~92 s`**, immutable image `sha256:786f1b04…` on both ranks and worker vision sidecar; smoke `391` on engine/modeld/LiteLLM; declared-tool schema and `Red` vision fixture passed |
| **Boot activation evidence** | Both ranks logged prepared read-only load (`0` written), PACK12, PAGE_SORT, L2 caps `6/10.75/12 MiB` at `200 GB/s`, full-vocab Markov, `DRAFT_TOPK=1`, `CHOOSE=par` |
| **Open qualification gaps** | 96K single-writer matched run, reverse-order BAAB repeat, L2-prefetch-default ablation, and malformed-DSML parser case |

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
