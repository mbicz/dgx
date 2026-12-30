# Full-Vocabulary GPU Semi-Autoregressive DSpark Markov (`TF_DSV41_DRAFT_FULL_MARKOV=1`) on `ArcFlash@v1.6.1` (`2026-12-29`)

Cross-boot ABBA benchmark study on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** running driver `595.112.07`, kernel `7.0.0-1028-nvidia-64k` (`kho=off`), and [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`36bad31b`) + `C4` + lossless `PACK12=both` (`ROUTER_ROUND=0`) + `TF_DSV41_PAGE_SORT=1` on [Mia EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`, unpruned `6/6` experts).

## Summary

- **Root bottleneck found via direct verify-graph profiling:** On unpruned `6/6` single-stream prose, stock `ArcFlash@v1.6.1` spent **`26.14 ms/round` (`91.4%`)** in target verification (`12.0 ms` at `R=2`, `15.3 ms` at `R=3` routed EXL3 experts; `8.6 ms` attention; `2.1–2.7 ms` RoCE exchange/gather) and only **`2.25 ms/round` (`7.9%`)** in DSpark drafting, emitting **`1.63 tok/round`** (`44.1%` draft acceptance).
- **Why CUDA DSpark was leaving `~13 pp` acceptance on the table:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) CUDA (`dspark_dev.zig`) selects only the **top-64 candidates per rank** (`128` gathered across `TP=2`) from the **raw context-only `base` logits** *before* applying DSpark's trained low-rank `markov_head(prev, id)` transition matrix (`w1`, `w2`, rank `256`). Any correct continuation token that needs the Markov transition bias to enter the top-64 on its rank is silently dropped before the Markov chain ever runs. *(Note: upstream TensorFold already has a full-vocab GPU Markov path on Apple Silicon Metal, but not on CUDA; [`RAD@v0.102.0`](https://github.com/metaspartan/RAD/releases/tag/v0.102.0) uses a single-user top-512 shortlist.)*
- **Zero-training, 100% lossless GPU fix (`TF_DSV41_DRAFT_FULL_MARKOV=1`, default OFF):**
  - Runs the semi-autoregressive Markov transition across the **entire `129,280`-token vocabulary** on GPU per draft step (`dsv41_ds_fm_init`, `dsv41_ds_fm_score`, `dsv41_ds_fm_step` — all zero-spill `sm_121` kernels, `+1.04 MiB` extra VRAM, `100%` CUDA-graphed).
  - Natively couples with `TF_DSV41_DS_HEAD2=1`: `glue.ds_head2` runs the 2-bit scan once (`projectScanOnly`), then each draft step adds `dot(w2[v], w1[prev[s]])` across all `V` rows, refines the top Markov-biased candidates in 6-bit via `dsv41_ds_head2_again`, gathers top-`k`, takes the global greedy step, and subtracts the Markov bias in exact sequential order back into the standard `[W][rows][2*k]` layout so `Chain`, `TF_DSV41_DRAFT_GRAPHS`, `TF_DSV41_SPEC_DRAFT`, and `T > 0` sampling remain unchanged.
- **Cross-boot ABBA result (zero training, full `129,280` vocab, unpruned `6/6` experts, `--sort turns` reset before every trial boot):**
  - **C1 prose (`bench.py`):** `55.24 / 55.67` → **`62.22 / 63.18 tok/s`** (**`+12.64%` med / `+13.49%` mean**, peak **`67.8 tok/s`**), acceptance **`0.4410 → 0.5706` (`+12.96 pp`)**.
  - **C1 `thinking=True` agent (6 deterministic coding/JSON/SQL/diff/prose prompts):** `73.23 / 73.24` → **`77.22 / 78.16 tok/s`** (**`+5.45%` agg / `+6.72%` med**), faster on **6/6 prompts**.
  - **C4 multi-stream prose:** `128.69` → **`146.35 tok/s`** (**`+13.72%`**, peak **`152.0 tok/s`**).

## 1. Mechanism & Kernel Footprint (`sm_121`)

In `dsv41_glue.fatbin`, three opt-in kernels (`TF_DSV41_DRAFT_FULL_MARKOV=1`) execute inside the captured DSpark CUDA graph without any host synchronization:

| Kernel | Grid / Block | `ptxas` Resource Profile (`sm_121`) | Role |
|---|---|---|---|
| `dsv41_ds_fm_init` | `(1, 1, 1)` / `32` | `REG:12 STACK:0 SHARED:1024 LOCAL:0` | Seeds `prev[s]` from staged anchor tokens |
| `dsv41_ds_fm_score` | `(blocks, 1, 1)` / `256` (8 warps) | `REG:40 STACK:0 SHARED:9216 LOCAL:0` | Reads `w2` once via `ef_ld_nc_evict_first128` across all `S` slots; computes `base[s, j, v] + dot(w2[vocab_lo + v], w1[prev[s]])` |
| `dsv41_ds_fm_step` | `(S, 1, 1)` / `256` | `REG:40 STACK:0 SHARED:3584 LOCAL:0` | Global greedy argmax over gathered `[W][S][2*k]`, exact sequential BF16→FP32 Markov subtraction back into `[W][S*n][2*k]`, updates `prev[s]` |

When `TF_DSV41_DS_HEAD2=1` is enabled (ArcFlash default), `dsv41_ds_head2_again` runs per step on the Markov-biased 2-bit scores, recovering **99.95%** of exact 6-bit head acceptance (`0.5717` vs `0.5720`) while saving **`0.50 ms/pass`** (`3.44 ms` vs `3.95 ms`).

## 2. Cross-Boot ABBA Results

All trial boots ran on the unmodified immutable stock container image (`sha256:17d97da5f4b96707604d954e757382068cea6f18e4c40264d111d9eaa4f2a78a`) with hash-verified read-only mounts of `tensorfold-dsv41` and `tf-dsv41` on both Sparks, fresh `--sort turns` allocator resets before every trial boot, and matched GPU clocks.

| Arm (independent cold boots) | C1 Prose med / mean tok/s | C1 Prose `acc/drafted` | C1 Agent (`thinking=True`) agg / med tok/s | C4 Multi-Stream agg tok/s | `draft.wait` ms | Page Sort (Spark A) |
|---|---:|---:|---:|---:|---:|---|
| `stock-open` | `55.14` / `55.72` | `0.4432` | `73.50` / `73.66` | `129.39` | `~2.25` | live stock |
| `stock-close` | `55.34` / `55.61` | `0.4387` | `72.96` / `72.81` | `127.98` | `~2.25` | live stock |
| **Stock ABBA Mean** | **`55.24` / `55.67`** | **`0.4410`** | **`73.23` / `73.24`** | **`128.69`** | `~2.25` | — |
| `full-markov-b1` (`DS_HEAD2=1`) | `62.18` / `63.17` | `0.5695` | `77.39` / `78.31` | `145.73` | `3.417` | `924 pure / 0 mixed`, `252.4 GB/s` |
| `full-markov-b2` (`DS_HEAD2=1`) | `62.26` / `63.18` | `0.5717` | `77.05` / `78.00` | `146.96` | `3.466` | `924 pure / 0 mixed`, `249.9 GB/s` |
| **`full-markov` (`DS_HEAD2=1`) Mean** | **`62.22` / `63.18`** | **`0.5706`** | **`77.22` / `78.16`** | **`146.35`** | **`3.442`** | — |
| **Delta vs Stock ABBA Mean** | **`+12.64%` / `+13.49%`** | **`+12.96 pp`** | **`+5.45%` / `+6.72%`** | **`+13.72%`** | `+1.19 ms` | — |
| `full-markov-head0` (`DS_HEAD2=0`) | `60.95` / `62.04` | `0.5720` | `76.09` / `76.44` | `145.72` | `3.949` | `924 pure / 0 mixed`, `250.1 GB/s` |

### Per-Prompt C1 Agent Breakdown (`thinking=True`, 256 tokens each)

| Prompt | Stock Mean (`open / close`) | `full-markov` Mean (`b1 / b2`) | Delta | Greedy Hash vs Stock |
|---|---:|---:|---:|---|
| `code_zig` | `77.48` (`77.75 / 77.21`) | **`80.57`** (`80.60 / 80.54`) | **`+3.99%`** | Exact |
| `code_py` | `78.10` (`78.20 / 78.00`) | **`78.67`** (`79.16 / 78.18`) | **`+0.73%`** | Exact |
| `json_tool` | `73.27` (`73.36 / 73.17`) | **`76.97`** (`77.08 / 76.87`) | **`+5.06%`** | Exact |
| `code_sql` | `72.66` (`72.85 / 72.46`) | **`78.31`** (`78.38 / 78.24`) | **`+7.78%`** | Verify-width FP tie-break |
| `agent_diff` | `72.87` (`73.96 / 71.78`) | **`78.03`** (`78.24 / 77.83`) | **`+7.09%`** | Exact |
| `prose_sys` | `66.28` (`66.21 / 66.36`) | **`71.43`** (`71.55 / 71.31`) | **`+7.76%`** | Exact |

## 3. Reliability, Sampling & Eliminated Blind Alleys

- **Runtime invariants across all 3 candidate boots (`b1`, `b2`, `head0`):**
  - `6,275` CUDA graph replays (`0` eager fallbacks, `0` host-vs-device candidate mismatches)
  - `120/120` GPU-vs-host chain checks (`0` differ)
  - `6,050/6,050` device-pick speculative starts (`0` unused)
  - `6,311/6,311` device chain rounds (`0` failed launches)
  - `2/2` coherent `T=0.7, top_p=0.95` sampled smoke replies
- **Why this beat every alternative tested in the same hill-climb:**
  - **DSpark micro-kernels (`X3LD_T8`/`MIX8` for `slots=4`, `DENSE_PDL`, `ROT_FOLD` bit 1, `L2PF`):** all passed `12/12` parity and landed within `<0.5%` noise because `draft.wait` was only `2.25 ms/round` (`7.9%` of round time).
  - **Trained `AFDSPK03` rerankers & Markov adaptive learner:** overfit or flat on held-out coding/agent workloads; even an aggressive candidate-rescue pack only lifted thinking agent by `+1.56%` vs `+5.45%` (`3.5×` larger) for exact full-vocab Markov with zero training.
  - **Pre-draft confidence skip & post-draft truncation:** regressed prose in offline replay (`-2.4%` using previous-round confidence).
- **Exact patch isolation:** Touches only `glue.cu`, `dspark_dev.zig`, `dspark_gpu.zig`, `kernels_glue_ops.zig`, `kernels_shapes.zig`, `kernels_ops.zig`, `catalog_geometry.zig`, `dsv41_spark_pending.zig`, `env_validate.zig`, and `env_validate_test.zig` — zero overlap with `PACK12`, `PAGE_SORT`, or `GLP`.
- **Upstream PR & integration stack:** Opened standalone [wojo/ArcFlash-DSV41-1214-4M-2x-Spark#3](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/3); full rebased stack (`PACK12` + `PAGE_SORT` + `DRAFT_FULL_MARKOV` + orthogonal fused TP=2 `GLP`) at [`mbicz/ArcFlash-DSV41-1214-4M-2x-Spark@develop`](https://github.com/mbicz/ArcFlash-DSV41-1214-4M-2x-Spark/tree/develop).
