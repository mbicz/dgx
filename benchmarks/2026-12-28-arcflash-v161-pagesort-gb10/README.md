# GB10 2 MiB Physical Page-Kind Sorting on `ArcFlash@v1.6.1` (`2026-12-28`)

Systematic hill-climbing study on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** running driver `595.112.07`, kernel `7.0.0-1028-nvidia-64k` (`kho=off`), and [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) (`36bad31b`) + `C4` + lossless `PACK12=both` (`ROUTER_ROUND=0`, [`MiaAI-Lab#367`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/367)) on [Mia EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`, unpruned `6/6` experts).

## Summary

- **Accepted & promoted:** In-process GB10 2 MiB VMM physical page-kind sorting (`TF_DSV41_PAGE_SORT=1`), adapting [`knapcio/ds41-fast@v0.20.3`](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.3) (`2fc97f78`) into TensorFold's `TF_DSV41_ARENA=pack` VMM chunk allocator (`Vmm.create_fn`).
  - Delivers **`+3.9%` to `+5.2%` bit-exact decode speedup** across `bench.py` (`dec_c1 54.92 → 57.67 tok/s`, `dec_x4 137.28 → 144.44 tok/s`), **`+2.9%` to `+4.9%`** across [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (`json_c4 133.94 → 140.45`, `prose_c4 127.31 → 132.94`), **`+3.2%` to `+4.6%`** on 12-prompt greedy wall time (`12/12` identical SHA-256 hashes), and **`0` stalls `>100 ms`** on `tool_stream` (`max 80.4–89.2 ms` vs `129–205 ms`).
  - Overhead: **`+6 s`** boot time, **`~90 MiB`** kernel slab (`SUnreclaim`), **`0`** inference kernel modifications, automatic fallback when two page kinds are not detected.
- **Rejected:** `TF_TP_PLAN_SPIN_US=100000` (from upstream [TensorFold](https://github.com/ashhart/TensorFold) `9651d229`) and `TF_CUDA_SCHED=spin` both landed inside control noise (`TF_TP_PLAN_DRAW` on a pinned core already wakes Rank 1 in `< 0.1 ms`).

## 1. Decode ceiling & cross-repo lever audit

At `R = 1` verify (unpruned `6/6` experts, `EXL3 2.92 bpw` with `6.0 bpw` `head.trellis`), each Spark reads `~2.70 GB/step` (`~1.05 GB` dense after `QKV_COLS`/`ENGRAM_X8_TP`/`PACK12`, `~1.10 GB` 6 routed experts, `~0.19 GB` shared experts, `~0.24 GB` LM head, `~0.12 GB` KV/Engram/activations).

- Mixed-page GB10 LPDDR5X bandwidth (`233–236 GB/s`) sets a pure streaming floor of `~11.6 ms`; single-kind sorted pages (`254–259 GB/s`) lower that floor to `~10.5 ms` (`-9%`), against live `verify[1] = 21.850 ms`.
- Audited open/recent work across `wojo/ArcFlash@v1.6.1`, `MiaAI-Lab`, `ashhart/TensorFold`, and `knapcio/ds41-fast@v0.20.3`:
  - **Already present or inactive on `ArcFlash@v1.6.1` + `C4`:** `MiaAI-Lab#368` (Engram reader CPU unpinning, already active), `MiaAI-Lab#361` (BF16 LM-head shadow screen; our checkpoint uses EXL3 `head.trellis`), `MiaAI-Lab#369`/`#370` (unused under `GM_FP8_V2=1`/`MHC_PF_FUSED=1`), `TensorFold` `064d4b6d` & `1b11ed2e` (already present), `TensorFold` `3c846ac6` (`fill_lanes=0` on `dsv41`).
  - **Tested below:** `TF_TP_PLAN_SPIN_US=100000`, `TF_CUDA_SCHED=spin`, and GB10 2 MiB physical page-kind sorting (`TF_DSV41_PAGE_SORT=1`).

## 2. Phase 0: GB10 2 MiB page-kind feasibility probe (`595.112.07` + `7.0.0-1028-nvidia-64k`)

Earlier community tests on 4 KiB kernels and R580 saw only `1.0–1.6 SD` separation. On `595.112.07` + `7.0.0-1028-nvidia-64k`, Majewski's 2 MiB pair-timing classifier separates both Sparks cleanly in `3.5–3.9 s`:

| Node | Pages probed | Unknown | Separation | One-kind BW | Mixed BW | Raw BW gain | External cross-process 96 GiB mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spark A | `56,182` | `3` (`0.0%`) | **`6.5 SD`** | `254 / 252 GB/s` | `233 GB/s` | **`+9.0%`** | `241.15 GB/s` (middle slices fray) |
| Spark B | `56,619` | `4` (`0.0%`) | **`8.2 SD`** | `257 / 259 GB/s` | `236 GB/s` | **`+9.7%`** | `244.63 GB/s` (middle slices fray) |

External cross-process pre-sorting only kept the top/bottom ~38% of slices pure because releasing all pages at Process 1 exit lets Linux's buddy allocator coalesce adjacent 2 MiB blocks across kinds. Holding the two classified 2 MiB handle piles **in-process** inside `Vmm.chunk()` and releasing only the exact `need` handles of one kind immediately before each `cuMemCreate(len)` prevents cross-kind coalescing and yields **`924 pure / 0 mixed` chunks** across the entire `99.86 GiB` weight arena (`251–255 GB/s` median readback across 40 slices, `257–261 GB/s` peak).

## 3. Rejected zero-recompile runtime spin levers (pinned `CALIB_FILE`, `2470 / 2483–2502 MHz`)

| Arm | Parity | 12-prompt greedy | `bench.py` `dec_c1` | `bench.py` `dec_x4` | `pf_32768` |
|---|---:|---:|---:|---:|---:|
| `CTRL-B` | `12/12` | `36.65 s` | `54.52 tok/s` | `127.59 tok/s` | `6,169 tok/s` |
| `TF_TP_PLAN_SPIN_US=100000` | `12/12` | `36.69 s` | `55.52 tok/s` | `131.64 tok/s` | `6,164 tok/s` |
| `+ TF_CUDA_SCHED=spin` | `12/12` | `36.75 s` | `55.08 tok/s` | `127.93 tok/s` | `6,157 tok/s` |
| `CTRL-C` | `12/12` | `36.83 s` | `55.27 tok/s` | `137.12 tok/s` | `6,164 tok/s` |

Both knobs landed within control noise and were rejected. The `127.6 → 137.1 tok/s` swing between identical controls illustrates the physical page-mix variance eliminated by `TF_DSV41_PAGE_SORT=1`.

## 4. `TF_DSV41_PAGE_SORT=0 vs 1` ABBAs (identical immutable image, pinned `CALIB_FILE`, `2470 / 2483–2502 MHz`)

### 4a. Untouched real Linux memory (`CTRL-PS-A` vs `CAND-PS-1`)

| Metric | `CTRL-PS-A` (`PAGE_SORT=0`) | `CAND-PS-1` (`PAGE_SORT=1`) | Delta |
|---|---:|---:|---:|
| **Greedy SHA-256 parity (`2,739` tok)** | baseline (`36.83 s`) | **`12/12` (`35.68 s`)** | **`+3.22%`** |
| **`bench.py` `dec_c1` / `dec_x4` (6-rep med)** | `54.92` / `137.28 tok/s` | **`57.67` / `144.44 tok/s`** | **`+5.01%` / `+5.22%`** |
| **`sparkDash` JSON `C1` / `C4`** | `71.12` / `133.94 tok/s` | **`73.15` / `140.45 tok/s`** | **`+2.85%` / `+4.86%`** |
| **`sparkDash` Prose `C1` / `C4`** | `62.23` / `127.31 tok/s` | **`64.13` / `132.94 tok/s`** | **`+3.05%` / `+4.42%`** |
| **`sparkDash` QA / cold raw `32K` / `128K`** | `28/30` · `6,690` / `6,763` | `28/30` · `6,704` / `6,781` | identical / `+0.2%` |
| **`smoothness` `steady_c2` / `steady_c4`** | `95.2` / `124.3 tok/s` | **`97.4` / `132.3 tok/s`** | **`+2.3%` / `+6.4%`** |
| **`smoothness` `tool_stream` (max / `>100 ms`)** | `67.2 tok/s` (`129.1 ms`, `2`) | **`74.0 tok/s` (`89.2 ms`, `0`)** | **`+10.1%`, `0` stalls** |
| **Real workloads (docs / tools / warm 45K / 4-batch)** | `3/3` · `3/3` · `0.373 s` · `18.32 s` | `3/3` · `3/3` · **`0.360 s`** · **`18.16 s`** | `-3.5%` warm / `-0.9%` batch |

In a separate fresh-calibration run (`CAND-PS-CAL` vs prior unsorted `21.850 / 69.761 ms, draft 3.105 ms`), `verify[16]` dropped to **`68.009 ms` (`-1.75 ms`, `-2.5%`)** and `draft` dropped to **`2.901 ms` (`-6.6%`)**.

### 4b. Carryover-reset causation proof (`--sort turns` before every arm)

Because unmapping a sorted `102.94 GiB` arena on exit leaves Linux's LIFO free list partially sorted for the immediately following process, we ran a second strict ABBA resetting both Sparks to 50/50 interleaved pages (`--sort turns`) before **every** arm:

| Arm (all reset to 50/50 mixed before boot) | Parity | 12-prompt greedy | `bench.py` `dec_c1` | `smoothness` `steady_c2` | `smoothness` `steady_c4` | `tool_stream` max stall (`>100 ms`) |
|---|---:|---:|---:|---:|---:|---:|
| `CTRL-RESET-A` (`PAGE_SORT=0`) | `12/12` | `37.25 s` | `54.86 tok/s` | `94.0 tok/s` | `125.1 tok/s` | `132.0 ms` (`1`) |
| **`CAND-RESET-1` (`PAGE_SORT=1`)** | **`12/12`** | **`35.63 s` (`+4.55%`)** | **`57.03 tok/s` (`+3.9%`)** | **`104.4 tok/s` (`+12.0%`)** | **`132.9 tok/s` (`+5.8%`)** | **`80.4 ms` (`0`)** |
| `CTRL-RESET-B` (`PAGE_SORT=0`) | `12/12` | `37.07 s` | `54.92 tok/s` | `92.3 tok/s` | `126.2 tok/s` | `205.4 ms` (`1`) |

`/proc/meminfo` diff across reset-controlled arms confirmed actual steady-state memory cost is only **`~90 MiB`** (`SUnreclaim` `+93 MiB` Spark A, `+89 MiB` Spark B; `MemAvailable 12.51 / 13.81 GiB` at KV check, zero warnings).

## 5. Live verification (`VISION=1`)

Promoted `ArcFlash@v1.6.1` + `C4` + `PACK12=both` (`ROUTER_ROUND=0`) + `TF_DSV41_PAGE_SORT=1` to live serving (`VISION=1` on worker, `10 s` idle unload):
- Booted in `92 s` (`0` unknown pages on both Sparks, `924 pure / 0 mixed` chunks, packed weight readback `251.2 / 255.5 GB/s` median, `MemAvailable 9.28 / 8.89 GiB`, zero warnings).
- Passed direct, gateway, and LiteLLM checks, tool calling, SSRF URL blocking (`HTTP 400`), `22/22` vision ordering (`repeated_first=0`), and live `smoothness` (`steady_c2 98.1 tok/s` `0` stalls, `steady_c4 129.3 tok/s` `0` stalls, `tool_stream 69.3 tok/s`).
