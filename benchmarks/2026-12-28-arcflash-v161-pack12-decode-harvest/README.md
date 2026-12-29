# 2026-12-28 — Lossless 12-bit `PACK12` Decode Harvest on `ArcFlash@v1.6.1`

**Result:** Audited recent [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) decode PRs (`#361`–`#370`) against [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`36bad31b8f`), ported and ABBA-benchmarked the two genuinely new bit-exact decode patches ([`#367`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/367) `PACK12=both` and [`#366`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/366) `FRONT_SPLIT=mhc`), identified and resolved an `ArcFlash@v1.6.1` `ROUTER_ROUND=1` × `L2PF` interaction at `R = 9..16`, and promoted **`ArcFlash@v1.6.1` + `C4` + `PACK12=both` (`ROUTER_ROUND=0`)** to live serving (`VISION=1`, unpruned `6/6` experts, `12/12` bit-exact greedy parity).

## 1. Triage of upstream Mia PRs (`#361`–`#370`) against `ArcFlash@v1.6.1`

| Upstream PR | Feature | Applicability on `ArcFlash@v1.6.1` (`C4`) |
|---|---|---|
| [`#367`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/367) | `TF_DSV41_PACK12=both` (lossless 12-bit shadow copies of BF16 router gates + mHC mixers for decode `<= 16` rows, GPU round-trip verified at boot) | **Ported & promoted** (`43` router gates `116.5 vs 153.8 MiB`, `80` mHC mixers `57.9 vs 75.0 MiB`, `+174.4 MiB/node` RAM, `0` mismatches) |
| [`#366`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/366) | `TF_DSV41_FRONT_SPLIT=mhc` (TP=2 mHC sum split with 64 B/row coefs piggybacked onto `attn`/`moe` exchanges) | **Ported & dropped** (requires `MHC_DEFER_AT=0` + `COEF_LATE=0`, losing ArcFlash deferred-coef overlap) |
| [`#364`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/364) | `L2PF_X_MB=9` | Already covered (`ArcFlash@v1.6.1` uses unified `L2PF_MB=12` and `QKV_COLS=1` `clipCols()` already trims site `.x` to `~10.5 MiB/table`) |
| `#361`, `#362`, `#368`, `#369`, `#370` | `HEAD_SCREEN`, `dense_gb10 k2=12`, Engram CPU pin, `f32` `PF_W2_COMBINE`, `mhc_pf.cu` stores | Already covered or dead path under `ArcFlash@v1.6.1` `C4` (`DS_HEAD2`, `ENGRAM_CPU=auto`, `GM_FP8_V2=1`, `MHC_PF_FUSED=1`) |
| [`#365`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/365) | `GAP=1` (host-work overlap beside GPU draft) | Deferred (heavy scheduling overlap with `CED_DEVICE` / `draft/lanes.zig`) |

## 2. The `ROUTER_ROUND=1` × `L2PF` interaction at `R = 9..16`

When `TF_DSV41_PACK12=both` is active, `l2pf` redirects site `.f` prefetch from the `153.8 MiB` BF16 router gates to the `116.5 MiB` 12-bit packed twins (`431.3 → 394.9 MiB` prefetched across 43 layers). Under `ArcFlash@v1.6.1`'s default `ROUTER_ROUND=1`:
- **`R = 1..8`:** `PACK12` `packed_kernel` reads those L2-warm 12-bit gates and beats control at every single row count (`-0.42` to `-1.05 ms/round`).
- **`R = 9..16`:** `ROUTER_ROUND=1` intercepts *before* `PACK12` and runs `round_kernel` against the **unprefetched BF16 gates**, adding `+0.57` to `+1.13 ms/round` across `R = 9..16` (even when `FRONT_SPLIT=mhc` replaced `mhc_pack12`).
- **Fix (`ROUTER_ROUND=0` / skipping `round_kernel` when a `PACK12` gate twin is resident):** Eliminated the entire `R = 9..16` penalty (`-0.73` to `-1.20 ms`), beating control across **13 of 16 verify row counts** (`R = 1..8` and `R = 10..14`).

## 3. Matched ABBA results (`2,470 / 2,483 MHz` identical clocks across all arms)

All arms ran on identical `ArcFlash@v1.6.1` `C4` unpruned `6/6` flags (`PARALLEL=4`, `512K` pool, `VISION=0`, `595.112.07` + `7.0.0-1028-nvidia-64k` + `spark-attic@v0.1.9`, root-cleared `/sessions` before each arm):

| Arm | Greedy parity (12 prompts) | Verify `R=1 / 2 / 8 / 11` (ms) | `bench.py` C1 / ×4 (tok/s) | SparkDash JSON C4 / Prose C4 | Smoothness `steady_c2` / `steady_c4` / `tool_stream` (`>100ms`) | Real 45K cold / 4-session batch |
|---|---|---:|---:|---:|---:|---:|
| **`CTRL-A`** (`ArcFlash@v1.6.1` + `C4`) | `12/12` | `22.61 / 25.02 / 46.03 / 57.60` | `54.64 / 126.30` | `134.32 / 126.96` | `94.6 / 126.5 / 68.1` (`1`) | `7.40 s` / `18.31 s` |
| **`CTRL-B`** (repeat control) | `12/12` | `22.13 / 24.52 / 49.05 / 57.74` | `54.03 / 131.29` | — | — | `7.41 s` / `18.28 s` |
| `PACK12` (`ROUTER_ROUND=1`, fresh calib) | `11/12` *(recalib depth)* | `21.76 / 24.03 / 44.98 / 57.77` *(R12–16 +1.0ms)* | `58.03 / 139.06` | `136.72 / 129.80` | `97.4 / 124.5 / 68.3` (`0`) | `7.41 s` / `18.34 s` |
| `PACK12-FS` (`+FRONT_SPLIT=mhc`, `DEFER_AT=0`) | `10/12` *(recalib depth)* | `21.93 / 24.11 / 45.68 / 57.72` | `54.17 / 123.48` | `134.28 / 128.05` | `97.3 / 128.9 / 71.4` (`0`) | `7.38 s` / `18.25 s` |
| **`P12-R0-FIXED`** (`PACK12=both + ROUTER_ROUND=0`, `CTRL-A` `CALIB_FILE`) | **`12/12` (bit-exact)** | *(identical calib)* | **`55.23 / 144.74`** | **`135.29 / 127.42`** | **`99.2 / 128.2 / 71.1`** (`0`) | **`7.38 s` / `18.26 s`** |
| **`P12-R0-CLEAN`** (`PACK12=both + ROUTER_ROUND=0`, fresh calib) | `10/12` *(recalib depth)* | **`21.85 / 24.09 / 45.32 / 56.72`** | `54.75 / 129.36` | **`136.57 / 129.07`** | **`98.9 / 130.6`** `/ 68.4` (`2`) | `7.39 s` / `18.29 s` |

## 4. Live validation (`VISION=1` on worker, `10 s` idle unload)

Promoted **`ArcFlash@v1.6.1` + `C4` + `PACK12=both` (`ROUTER_ROUND=0`)** to live serving (`VISION=1`, `CED_DEVICE ways=4 final=true compact=true chat=2`, `MemAvailable` `8.72 / 9.72 GiB`):
- **Live streaming smoothness (`0` stalls `>100 ms`, `0` errors):** `steady_c2` **`100.2 tok/s`** (`+4.8%` vs `95.6` on plain `ArcFlash@v1.6.1`, `P50 17.7 ms`, `Max 55.2 ms`), `steady_c4` **`129.0 tok/s`** (`P50 24.1 ms`, `Max 86.5 ms`), `tool_stream` **`69.7 tok/s`** (`+8.1%` vs `64.5`, `P50 26.6 ms`, `P99 51.3 ms`, `Max 96.1 ms`).
- **Functional & security gates:** `toolcheck.py` `OK`, `vision_order.py` **`22/22`** (`repeated_first=0`), external image URL blocked (`HTTP 400`), warm-session concurrent 4-session batch `4.91 s` (`6/6` serial).

## 5. Cumulative speedup across all measured dimensions

Comparing the starting baselines on identical 2× DGX Spark hardware against the current live stack (`ArcFlash@v1.6.1` + `C4` + `Mia#367` `PACK12` on `595.112.07` + `spark-attic@v0.1.9`, unpruned `6/6`, `VISION=1`):

| Dimension | `Mia@v1.6.1` (`EXPERT_TOPP=0.85`, pruned) | `ArcFlash@v1.4.0` Q (stock, unpruned `6/6`) | **Current live stack (unpruned `6/6`)** | Total gain vs `Mia@v1.6.1` | Total gain vs `ArcFlash@v1.4.0` Q |
|---|---:|---:|---:|---:|---:|
| **Real 45K doc cold prefill** | `17.99 s` (`2,523 tok/s`) | `8.14 s` (`5,576 tok/s`) | **`7.31–7.38 s`** (`~6,150 tok/s`) | **`2.44×` faster (`-59%`)** | **`+11.3%`** |
| **Real 45K doc warm follow-up** | `0.50 s` | `0.40 s` | **`0.362–0.370 s`** | **`-27%` latency** | **`-9%` latency** |
| **Real 4-session workflow batch** | `40.26 s` | `21.72 s` | **`18.11–18.26 s`** | **`2.21×` faster (`-55%`)** | **`+19.0%` (`-16%` wall)** |
| **`377K` needle prefill** | — | `64.94 s` (`5,753 tok/s`) | **`58.57 s` (`6,438 tok/s`)** | — | **`+11.9%`** |
| **SparkDash cold raw (8K / 32K / 128K)** | `2,820 / 3,110 / 2,870` | `4,926 / 6,061 / 6,161` | **`5,690 / 6,731 / 6,799`** | **`2.02× / 2.16× / 2.37×`** | **`+15.5% / +11.1% / +10.4%`** |
| **SparkDash decode Prose (C1 / C4)** | `58.3 / 125.0 tok/s` | `55.6 / 118.4 tok/s` | **`65.2 / 129.1 tok/s`** | **`+11.8% / +3.3%`** | **`+17.3% / +9.0%`** |
| **SparkDash decode JSON (C1 / C4)** | `65.7 / 127.6 tok/s` | `62.6 / 125.0 tok/s` | **`72.8 / 136.6 tok/s`** | **`+10.8% / +7.1%`** | **`+16.3% / +9.3%`** |
| **Live streaming `steady_c2` / `tool_stream`** | — | `95.6 / 64.5` *(on `ArcFlash@v1.6.1` + `C4`)* | **`100.2 / 69.7 tok/s`** (`0` >100ms) | — | **`+4.8% / +8.1%`** *(vs plain `ArcFlash@v1.6.1` + `C4`)* |
| **Strict tool workflow accuracy** | `17/18` | `18/18` | **`18/18`** (`3/3` per run) | **no pruning misses** | preserved |
| **Post-boot `MemAvailable` (A / B)** | — | `6.7 / 8.1 GiB` *(on `580.178`)* | **`8.7 / 9.7 GiB`** *(with `VISION=1` + `PACK12`)* | — | **`+1.6–2.0 GiB/node`** |
