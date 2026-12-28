# 2026-12-27 — `ArcFlash@v1.4.0` promotion, unpruned 6/6 hill-climb, and fused TP=2 GLP

**Result:** Promoted [**`ArcFlash@v1.4.0` Quality**](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.4.0) ([EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), unpruned 6/6 experts, `VISION=1` on worker) to live serving, hill-climbed its unpruned configuration from `21.58 s` down to **`18.95 s`** on the 4-session real workflow batch (`+13.8%` faster, `6,547 tok/s` cold 128K raw, `377K` needle `CORRECT`), and forward-ported **GLP spec-3 steering** with a fused CUDA `mHC post + GLP fold` kernel and Rank-1 TP=2 fix (`27/32` compliance, **`19.72 s`** batch — faster than unoptimized unsteered ArcFlash Quality).

## 1. Vision-on parity (`VISION=1` on worker node)

Moving `ArcFlash@v1.4.0` Quality live with `VISION=1`, `VISION_ON_WORKER=1`, `VISION_ALLOW_URLS=0`, and `512K` split KV pool inside the `2,044 MiB` display carveout showed zero speed penalty versus the isolated `VISION=0` trial (`21.58 s` vs `21.72 s` 4-session batch; `56.7/122.1` vs `55.8/122.5` SparkDash prose; `6,067/6,174` vs `6,061/6,161` cold 32K/128K prefill; `22/22` vision ordering; `7/7` needles up to `377K`).

Operational finding: when a `377K`-token prefill started immediately after a vision batch, the worker node's hot vision process (`~2.7 GiB` combined RSS + CUDA context) overlapped with the `3,037 MiB` 8K prefill workspace and tripped the memory guard (`878 MiB` available). Lowering `VISION_IDLE_UNLOAD_S` from `60` to `10` reclaimed worker headroom in `10 s` (`6.4 GiB` available) and passed the `377K` needle cleanly (`61.62 s` prefill, `6,119 tok/s`, `CORRECT`).

## 2. Unpruned 6/6 ArcFlash hill-climb (ABBA controls, clocks `2,457–2,496 MHz`)

Checkpoint accounting showed that default `PROFILE=quality` read `629.2 MB/Spark` of replicated BF16 `engram.wkv` weights on every decode step (~`1.9 ms/step`), which `ENGRAM_X8=1 + ENGRAM_X8_TP=1` reduces to `157 MB/Spark` **bit-exactly** on the Mia `2.92 bpw` weights (boot self-check: `every value exact, the same bytes out at 2-16 rows`; DSpark draft pass `3.61 → 3.22 ms`, 16-row verify `73.88 → 70.41 ms`).

| Arm (all `POOL_TOKENS=524288` except `L4`/`L5`) | `bench.py` C1 / x4 | `bench.py` 32K PF | SparkDash Prose C1/C4 | SparkDash Cold 32K/128K (raw) | Real 45K Doc Cold / Warm | Real 4-Session Batch | Smoothness Max (`c2/c4/tool`) | Accuracy (`SD · Docs · Tools · Conc`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Control (`PROFILE=quality`, live `VISION=1`) | `49.7 / 127.1` | `5,746` | `56.7 / 122.1` | `6,067 / 6,174` | `8.14 s / 0.39 s` | `21.58 s` | `57.9 / 91.3 / 101.5 ms` | `28/30 · 3/3 · 3/3 · 12/12` |
| **`L1`** (`+ ENGRAM_X8=1 + ENGRAM_X8_TP=1`, bit-exact) | **`53.8`** / `126.0` | `5,746` | **`61.2 / 124.9`** | `6,063 / 6,172` | `8.05 s / 0.39 s` | `21.40 s` | `55.1 / 88.0 / 92.1 ms` | `28/30 · 3/3 · 3/3 · 12/12` |
| **`C1`** (`L1` + `ENGRAM_OWN_PF=1`, `ENC_CQSP64_START=0`, `PREFILL_EVEN_ROWS=2048`, `ADAPT_BYPASS=0`, `ATTN_WR_MAX_ROWS=48`, `ROCE_CPU=18`, `NCCL_MAX_NCHANNELS=8`, `GM_GU2=1`, `GRAPHS_MAX=48`, `PREFILL_SHARE=0.95`, `PREFILL_DECODE_ROWS=8064`, `BATCH_SHORT=2048`, `ENDING_FIRST=1`, bit-exact BF16 wire) | `53.2 / 118.8` | `5,907` | `60.9 / 124.0` | `6,244 / 6,369` | `7.84 s / 0.39 s` | **`19.41 s`** | `58.6 / 91.6 / 85.0 ms` | `28/30 · 3/3 · 3/3 · 12/12` |
| **`C4` (promoted live)** (`C1 + MHC_PF_FP8_COMM=1`, FP8 E4M3 per-row scale on split-mHC RoCE wire) | `52.3` / **`139.8`** | **`6,031`** | `59.0 / 124.5` | **`6,434 / 6,547`** | **`7.65 s / 0.38 s`** | **`18.96 s`** *(live `VISION=1`: `18.95 s`)* | **`56.9 / 87.2 / 93.9 ms`** (`0` >100 ms) | `28/30 · 3/3 · 3/3 · 12/12` · `20/20` conc · `3/3` + `377K` needle |
| `L4` (lossy `EXPERT_TOPP=0.90`, `POOL=1.9M`) | `54.7 / 130.4` | `5,904` | `61.6 / 129.6` | `6,247 / 6,390` | `7.86 s / 0.39 s` | `21.93 s` | `53.4 / 86.2 / 137.5 ms` | `28/30 · 3/3 · 3/3 · 12/12` |
| `L5` (lossy `EXPERT_TOPP=0.85`, `POOL=1.9M`)* | `54.7 / 127.3` | `5,605`* | `66.1 / 135.0` | `5,903 / 6,023`* | `8.27 s / 0.38 s` | `22.58 s`* | `50.8 / 77.7 / 81.1 ms` | `28/30 · 3/3 · 3/3 · 12/12` |

\* `L5` booted with lower head-node `MemAvailable` (`8.49 GiB`), triggering silent `CQSP-64` disable and `2,048-row` prefill fallback.

### Rejected levers (measured and discarded)
- **`POOL_TOKENS=1900000`:** Triggered a `2.0 GiB` memory-guard kill on the head node (`2,031 MiB` available for `4.04 s`) during `45K` prefill alongside the API gateway; keeping `524,288` tokens (`530 MiB` in display carveout) + `MEMGUARD_GIB=1.5` (aligned with ArcFlash's `PF_WS_FLOOR_GIB=1.4`) eliminated false kills.
- **`PF_16K=1`:** Required `6,090 MiB` prefill workspace, exceeded the rank budget, fell back to `8,064` rows, and disabled `CQSP-64`.
- **`ROUTER_SK=1` + `L2PF_MB=20 / PACE_GBPS=230 / CTAS=4` (`C2`):** Regressed SparkDash decode (`56.4` vs `60.9` prose C1) and added two tool-stream stalls (`108.1 ms`).
- **`HYBRID_CONTAINS=0 + TF_DSV41_TREE=2` (`C3`):** Booted cleanly but errored on decode (`12` errors in `bench.py`).
- **`PF_OVERLAP=2` / `PF_TBO=1`:** Incompatible with `SHORT_JOIN=1`.
- **Lossy `EXPERT_TOPP=0.90 / 0.85`:** Faster on synthetic single-prompt decode (`+4–10%`) but slower end-to-end than unpruned lossless `C1` / `C4` on mixed 4-session agent batches (`21.93–22.58 s` vs `18.96–19.41 s`).

## 3. Fused TP=2 GLP spec-3 steering on `ArcFlash@v1.4.0`

Forward-porting GLP spec-3 (`project` mode at `hc_fold_pre_engram`, layers 1–30, `alpha=1.0`) onto `ArcFlash@v1.4.0`'s split-mHC (`TF_DSV41_MHC_PF_SPLIT=1`) and `ENC_CQSP64` prefill required three fixes/optimizations:
1. **Rank-1 TP=2 steering bug fix:** `tf-dsv41 follow` previously never loaded the GLP vector on Rank 1, leaving half the rows unsteered in split-mHC TP=2 prefill. Propagating `TF_DSV41_GLP` / `TF_DSV41_GLP_ALPHA` to Rank 1 lifted compliance on a 32-prompt refusal probe from `1/32` (unsteered) and `10–12/32` (Rank-0-only) to **`27/32` (`0` garbled)**.
2. **`ENC_CQSP64` dual-panel projection:** Both attention panels in `L.part` are projected before `cqsp_local` swaps panels across ranks.
3. **Fused CUDA kernel (`dsv41_mhc_pf_post_glp_kernel`):** Single-pass 320-thread/row kernel fusing `mHC post_only + GLP fold projection` on whole slices (`glp_site_rows=0`), halving synthetic 32K prefill overhead from `−4.93%` (`5,509 tok/s` unfused) to **`−2.51%`** (`5,649 tok/s` fused; SparkDash `−0.2% / −1.0% / −0.6%` at 8K/32K/128K), right at the ~`2.6%` DRAM bandwidth floor.

Combined with the **`C1` lossless tuning stack** (`GLP-fused-C1`, unpruned 6/6 experts, both ranks steered):
- **`bench.py` C1 decode:** **`54.6 tok/s`** (`+9.9%` vs baseline unsteered ArcFlash Quality `49.7`)
- **SparkDash:** Prose `58.3 / 120.0`, JSON `64.1 / 129.0`, Cold 8K/32K/128K raw **`4,989 / 6,097 / 6,249`** (faster than baseline unsteered ArcFlash Quality at all three lengths), Quality **`29/30`**
- **Real workloads:** `3/3` serial docs (`8.01 s` cold / `0.39 s` warm), `3/3` serial tools, **`19.72 s`** 4-session concurrent batch (`+9.4%` faster than baseline unsteered ArcFlash Quality `21.58 s`; `10/12` concurrent pass, `0` server errors)
- **Long-context & smoothness gates:** `0` stalls >100 ms (`55.3 / 92.5 / 98.6 ms`), `3/3` needles (`8K / 32K / 128K` at `6,151 tok/s`), `20/20` concurrent tool calls, **`39/39` `exact.py` cases** up to `100K` tokens (`0` errors, `0` failed checks, bit-identical repeat/resume hashes).
