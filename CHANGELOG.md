# Changelog

Reverse-chronological record of serving changes, OS/driver upgrades, and benchmark studies on the 2× DGX Spark (`ASUS GX10`) fleet. Full tables, methodology, and sanitized receipts live under [`benchmarks/`](benchmarks/).

## 2026-12-30 — Memory-guard headroom after a worker kill

- Under four concurrent `153K–208K`-token agent sessions with the vision worker resident (`2.86 GiB` RSS), worker `MemAvailable` stayed under the `1.5 GiB` guard for `4,047 ms` (low `1,256 MiB`) and memguard killed rank 1 (`NV_ERR_NO_MEMORY` the same second). `16` other dips that day recovered; the head logged none. modeld had the lane ready again in about two minutes.
- Staged in the stock lane's `local.sh` (next launch): `MEMGUARD_HOLD_S 4→10`, `FLOOR_HARD_GIB 1.4→1.8`, `PF_WS_FLOOR_GIB 1.4→2.0`, `GRAPH_FLOOR_GIB 3.5→4.0`, `GRAPHS_MAX 48→32`, `SESSION_RESIDENT_GIB 1.0→0.25`, `VISION_IDLE_UNLOAD_S 10→5`. `DRY_RUN=1` passes; not yet verified under load and performance not re-measured.
- Documented upstream as comments only: [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#5](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/5).
- **Report:** [`benchmarks/2026-12-30-memguard-headroom/`](benchmarks/2026-12-30-memguard-headroom/README.md)

## 2026-12-29 — Full-vocabulary GPU semi-autoregressive DSpark Markov (`TF_DSV41_DRAFT_FULL_MARKOV=1`) on `ArcFlash@v1.6.1`

- Profiled `ArcFlash@v1.6.1` decode graphs directly on 2× GX10: target verification consumes `26.14 ms/round` (`91.4%`; `12.0 ms` at `R=2`, `15.3 ms` at `R=3` routed EXL3 experts) while `draft.wait` is only `2.25 ms/round` (`7.9%`), ruling out DSpark micro-kernel tweaks (`T8/MIX8`, `DENSE_PDL`, `ROT_FOLD`, `L2PF` all passed `12/12` parity inside noise) and trained/confidence-skip drafter heuristics.
- Diagnosed the root CUDA DSpark bottleneck: [TensorFold](https://github.com/ashhart/TensorFold) CUDA selects only top-64 candidates per rank (`128` across `TP=2`) from raw `base` logits *before* adding `markov_head(prev, id)` (unlike TensorFold's Metal path, which already runs full-vocab GPU Markov).
- Implemented opt-in, zero-training, CUDA-graphed full-vocabulary (`129,280`-token) GPU Markov scoring natively coupled with per-step `TF_DSV41_DS_HEAD2=1` 6-bit refinement (`TF_DSV41_DRAFT_FULL_MARKOV=1`, default OFF; zero-spill `sm_121` kernels `dsv41_ds_fm_init`/`score`/`step`, `+1.04 MiB` extra VRAM).
- Verified in a carryover-reset cross-boot ABBA on unpruned `6/6` experts (`stock-open` → `full-markov-b1` → `full-markov-head0` → `full-markov-b2` → `stock-close`, `6,275` CUDA graph replays, `0` eager, `120/120` chain checks): **`+13.49%` C1 prose** (`55.67 → 63.18 tok/s` mean, peak `67.8`, acceptance `0.4410 → 0.5706`, `+12.96 pp`), **`+5.45%` agg / `+6.72%` med C1 `thinking=True` agent** (`73.23 → 77.22 tok/s`, faster on `6/6` prompts), and **`+13.72%` C4 multi-stream** (`128.69 → 146.35 tok/s`, peak `152.0`). Per-step `DS_HEAD2=1` matched exact 6-bit head acceptance (`0.5717` vs `0.5720`) while saving `0.50 ms/pass`.
- Opened standalone upstream PR [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#3](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/3) and published the rebased 4-patch integration branch (`PACK12` + `PAGE_SORT` + `DRAFT_FULL_MARKOV` + orthogonal fused TP=2 `GLP=1`) at [`mbicz/ArcFlash-DSV41-1214-4M-2x-Spark`](https://github.com/mbicz/ArcFlash-DSV41-1214-4M-2x-Spark).
- Promoted offline-built immutable images to live serving (`VISION=1`, unpruned `6/6`): live stock (`67.3–70.2 tok/s` 256-tok C1 prose, `81.5 s` boot, `get_weather` tool OK, vision SSRF `HTTP 400`) and verified the optional fused TP=2 `GLP=1` lane (`63.7–64.3 tok/s` 256-tok C1 prose, `94.0 s` boot, `30` steered layers on both ranks).
- **Report:** [`benchmarks/2026-12-29-arcflash-v161-full-markov-dspark/`](benchmarks/2026-12-29-arcflash-v161-full-markov-dspark/README.md)

## 2026-12-28 — GB10 2 MiB physical page-kind sorting (`TF_DSV41_PAGE_SORT=1`) on `ArcFlash@v1.6.1`

- Audited remaining decode levers across [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1), [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [TensorFold](https://github.com/ashhart/TensorFold), and [`knapcio/ds41-fast@v0.20.3`](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.3); rejected `TF_TP_PLAN_SPIN_US=100000` and `TF_CUDA_SCHED=spin` in a matched ABBA (inside noise).
- Probed GB10 2 MiB physical page kinds on `595.112.07` + `7.0.0-1028-nvidia-64k`: `6.5 / 8.2 SD` separation (`99.99%` classified in `3.5–3.9 s`), **`254–259 GB/s`** single-kind vs **`233–236 GB/s`** mixed (`+9.0%` / `+9.7%`). Integrated in-process VMM handle exchange (`TF_DSV41_PAGE_SORT=1`) into TensorFold's `TF_DSV41_ARENA=pack` allocator (`924 pure / 0 mixed` chunks, `~90 MiB` slab cost, `+6 s` boot).
- Verified **`+3.9%` to `+5.2%` bit-exact decode speedup** (`12/12` greedy SHA-256 parity) in both untouched-memory (`dec_c1 54.92 → 57.67`, `dec_x4 137.28 → 144.44`, `sparkDash` `json_c4 133.94 → 140.45`, `prose_c4 127.31 → 132.94`) and carryover-reset (`--sort turns`) ABBAs (`37.25 → 35.63 → 37.07 s`, `dec_c1 54.86 → 57.03 → 54.92`, `steady_c2 94.0 → 104.4 → 92.3`, `steady_c4 125.1 → 132.9 → 126.2`, `0` stalls `>100 ms` on `tool_stream`).
- Promoted to live serving (`VISION=1`, `251.2 / 255.5 GB/s` median weight readback, `22/22` vision ordering), staged parity build on the optional fused TP=2 GLP lane (`PACK12=both` + `TF_DSV41_PAGE_SORT=1`), and opened [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#2](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/2).
- **Report:** [`benchmarks/2026-12-28-arcflash-v161-pagesort-gb10/`](benchmarks/2026-12-28-arcflash-v161-pagesort-gb10/README.md)

## 2026-12-28 — Lossless 12-bit `PACK12` decode harvest on `ArcFlash@v1.6.1`

- Audited [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) decode PRs `#361`–`#370` against [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`C4`); ported and ABBA-benchmarked [`#367`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/367) (`TF_DSV41_PACK12=both`) and [`#366`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/366) (`TF_DSV41_FRONT_SPLIT=mhc`).
- Isolated an `ArcFlash@v1.6.1` `ROUTER_ROUND=1` × `L2PF` mismatch at `R = 9..16`: switching to `ROUTER_ROUND=0` (or skipping `round_kernel` when a `PACK12` gate twin is resident) eliminated `+0.73` to `+1.20 ms` across `R = 9..16`, beating control on `13/16` verify row counts (`R = 1..8`, `R = 10..14`) with `12/12` bit-exact greedy parity under fixed `CALIB_FILE`. Dropped `FRONT_SPLIT=mhc` (required disabling `MHC_DEFER_AT=exchange` and `COEF_LATE=1`).
- Promoted `ArcFlash@v1.6.1` + `C4` + `PACK12=both` (`ROUTER_ROUND=0`) to live serving (`VISION=1`): live `steady_c2` **`100.2 tok/s`** (`+4.8%`), `steady_c4` **`129.0 tok/s`**, `tool_stream` **`69.7 tok/s`** (`+8.1%`), `0` stalls `>100 ms`, `22/22` vision ordering.
- **Report:** [`benchmarks/2026-12-28-arcflash-v161-pack12-decode-harvest/`](benchmarks/2026-12-28-arcflash-v161-pack12-decode-harvest/README.md)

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
