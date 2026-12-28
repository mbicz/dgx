# Changelog

Reverse-chronological record of serving changes, OS/driver upgrades, and benchmark studies on the 2× DGX Spark (`ASUS GX10`) fleet. Full tables, methodology, and sanitized receipts live under [`benchmarks/`](benchmarks/).

## 2026-12-28 — Host R595 (`595.112.07`), CUDA `13.3` vs `13.5`, and `ArcFlash@v1.6.1`

- Upgraded both Sparks to Canonical-signed **NVIDIA `595.112.07`** + kernel **`7.0.0-1028-nvidia-64k`** (`kho=off`) with stock [`spark-attic@v0.1.9`](https://github.com/bertholomus/spark-attic) (`0` validation mismatches, `+3.7–3.9 GiB/node` free RAM, `+6–8%` decode, `+7.5%` 8K cold prefill).
- Isolated `CUDA 13.3` vs `CUDA 13.5` in two matched ABBA runs on `ArcFlash@v1.6.0`: toolkit-only `13.5` regressed decode due to a `libcuda 13.3` (`610.43.02`) driver-API mismatch; full end-to-end `CUDA 13.5` (`cuda-compat-13-5` `620.70.10` + `NCCL 2.32.7`) erased the regression and matched `CUDA 13.3` identically (`0.0%` net delta), so production stays on plain audited `pytorch:26.07-py3` (`CUDA 13.3`).
- Promoted [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`36bad31b8f`, native `PARALLEL=4` `CED_DEVICE`) on both the primary unsteered lane (**`18.11 s`** real 4-session batch, **`58.57 s` / `6,438 tok/s`** `377K` needle) and the optional fused TP=2 GLP lane (**`18.55 s`** batch, **`59.27 s` / `6,362 tok/s`** `377K` needle).
- Opened [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#1](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/1) for checkpoint-aware `ENGRAM_X8=auto` + `ENGRAM_X8_TP=1` + `ENGRAM_OWN_PF=auto` in `PROFILE=quality`.
- **Report:** [`benchmarks/2026-12-28-r595-cuda135-and-arcflash-v161/`](benchmarks/2026-12-28-r595-cuda135-and-arcflash-v161/README.md)

## 2026-12-27 — `ArcFlash@v1.4.0` promotion, unpruned `6/6` tuning, and fused TP=2 GLP

- Promoted [`ArcFlash@v1.4.0` Quality](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.4.0) (unpruned `6/6` experts, `VISION=1` on worker with `10 s` idle unload) to live serving with zero speed penalty vs `VISION=0`.
- Hill-climbed the unpruned `6/6` stack (`L1 → C1 → C4`), cutting the real 4-session batch from `21.58 s` to **`18.95 s`** (`+13.8%` faster, `6,547 tok/s` cold 128K raw, `377K` needle `CORRECT`), outperforming lossy `EXPERT_TOPP=0.90 / 0.85` on mixed agentic batches.
- Forward-ported GLP spec-3 steering onto `ArcFlash@v1.4.0` with a Rank-1 TP=2 fix (`10–12/32 → 27/32` compliance), `ENC_CQSP64` dual-panel projection, and a fused `mHC post + GLP fold` CUDA kernel (**`19.72 s`** batch, `39/39` `exact.py` up to `100K`).
- **Report:** [`benchmarks/2026-12-27-arcflash-v140-tuning-and-fused-glp/`](benchmarks/2026-12-27-arcflash-v140-tuning-and-fused-glp/README.md)

## 2026-12-27 — DeepSeek-V4.1-Flash-1214 TP2 four-arm comparison

- Benchmarked [`Mia@v1.5.2`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/releases/tag/v1.5.2), [`Mia@v1.6.1`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/releases/tag/v1.6.1), [`ArcFlash@v1.4.0` Quality](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.4.0), and [`ds41-fast@v0.20.0`](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.0) (CUDA 13.0, NVMe offload, `DS41_PAGE_KINDS=1`) on identical hardware and prompts.
- `ArcFlash@v1.4.0` Quality won real 45K doc prefill (**`8.14 s` / `5,576 tok/s`**), 4-session concurrent batch (**`21.72 s`**), and strict tool accuracy (**`18/18`**); `ds41-fast@v0.20.0` led synthetic SparkDash 128K filler (`7,775 tok/s`, `6 ms` warm hit) but dropped `−64%` on real 45K docs (`2,769 tok/s`, `4.2 TB` NVMe reads).
- **Report & JSON receipts:** [`benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/`](benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md)
