# dgx

Live serving notes and apples-to-apples community recipe benchmarks on **2× NVIDIA DGX Spark (ASUS GX10, Grace Blackwell GB10 `sm_121`, 128 GB unified memory each)** joined by a direct dual-rail 200GbE ConnectX-7 RoCEv2 DAC cable.

I do not maintain separate inference recipes here. This repository exists to document **what I currently run, why I chose it, and how community recipes actually compare** on identical hardware under both synthetic benchmarks (`SparkDash`) and realistic agentic workloads (45K-token cold docs, warm prefix follow-ups, multi-turn tool calls, and concurrent mixed sessions).

---

## Current status (2026-12-27)

| Role | Status | Recipe / Build | Weights | Why |
|---|---|---|---|---|
| **Currently live** | Serving | [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`v1.5.2`, `f8a36308`) | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`d6b31baf`) | Proven daily driver (vision on, `EXPERT_TOPP=0.85`). |
| **Next planned upgrade** | Benchmark winner | [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) (`v1.4.0`, **Quality** preset) | Same EXL3 `2.92 bpw`, **unpruned 6/6 experts** | **2.2× faster** real 45K doc prefill, **1.85×–2.07× faster** 4-session real batches, **18/18** strict tool accuracy, zero NVMe offload wear. Pending vision-on validation before cutover. |
| **Evaluated, parked (2× Spark)** | Benchmarked | [MiaAI-Lab v1.6.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`1035d447`) | Same EXL3 `2.92 bpw`, `EXPERT_TOPP=0.85` | Stock defaults (`PF_MOE_FP8=0`, `PF_4K=0`) match v1.5.2 on prefill (`~2.5K` real / `~3.1K` synthetic) and miss 1/18 tool calls under expert pruning. |
| **Evaluated, parked (2× Spark)** | Benchmarked | [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast) (`v0.20.0`, CUDA 13.0) | Original native `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f4`) | Outstanding engineering (`6 ms` warm repeat, `7.8K` synthetic 128K prefill, `73 s` boot), but on 2 Sparks 113/384 routed experts live on NVMe: real 45K doc prefill drops **−64%** (`2,769 tok/s`) with `4.2 TB` NVMe reads across 14 minutes, slower C1/C4 decode, and no measured QA/tool advantage over unpruned EXL3. |

---

## Hardware & OS baseline

- **Nodes:** 2× ASUS GX10 (NVIDIA GB10 Grace Blackwell `sm_121`, 20 ARM64 cores, 128 GB LPDDR5x unified memory, 1 TB internal NVMe per node).
- **Interconnect:** Single 200G QSFP56 passive DAC between Port 0 ↔ Port 0, exposing two PCIe Gen5 x4 RoCEv2 rails (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID index 3).
- **Host stack:** Ubuntu 24.04 ARM64, kernel `7.0.0-1019-nvidia-64k`, NVIDIA driver `580.178.04` (CUDA `13.0`), `vm.watermark_boost_factor=0`, **no GPU application clock cap** (busy clocks `2,431–2,483 MHz` across all runs).
- **Storage discipline:** All runtime Engram tables and `ds41-fast` rank packs run **100% from each Spark's internal NVMe** during benchmarks (zero USB-C I/O verified via `/sys/block/sda/stat`).

---

## Latest benchmark summary — DeepSeek-V4.1-Flash-1214 (TP=2)

Full methodology, caveats, telemetry, and machine-readable JSON receipts live in [benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/](benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md).

| Condition / Metric | Mia v1.5.2 (baseline) | Mia v1.6.1 | ArcFlash v1.4.0 Quality | Majewski `ds41-fast` v0.20.0 |
|---|---|---|---|---|
| **Vision** | ON (`VISION=1`) | OFF (`VISION=0`) | OFF (`VISION=0`) | OFF (`--no-vision`) |
| **Weights / pruning** | EXL3 2.92 bpw (`TOPP=0.85`) | EXL3 2.92 bpw (`TOPP=0.85`) | EXL3 2.92 bpw (**6/6 unpruned**) | **Original native** (`271/384` in RAM) |
| **CUDA / Runtime** | TF `83b5b7f1` / CUDA 13.3 | TF `83b5b7f1` / CUDA 13.3 | TF `1ce28b96` / CUDA 13.3 | `ds41-fast` v0.20.0 / **CUDA 13.0** |
| **Busy GPU clock (node 0 / 1)** | `2,437 / 2,470 MHz` | `2,431 / 2,450 MHz` | `2,444 / 2,476 MHz` | `2,470 / 2,483 MHz` |
| **SparkDash 8K cold** (raw / adj) | 2,826 / 3,036 (`2.91 s`) | 2,820 / 3,031 (`2.91 s`) | **4,926 / 5,612 (`1.67 s`)** | 3,453 / 5,512 (`2.38 s`) |
| **SparkDash 32K cold** (raw / adj) | 3,114 / 3,174 (`10.53 s`) | 3,110 / 3,171 (`10.54 s`) | 6,061 / 6,299 (`5.41 s`) | **6,925 / 8,524 (`4.73 s`)** |
| **SparkDash 128K cold** (raw / adj) | 2,870 / 2,883 (`45.68 s`) | 2,870 / 2,883 (`45.68 s`) | 6,161 / 6,220 (`21.28 s`) | **7,775 / 8,208 (`16.86 s`)** |
| **Warm exact-repeat TTFT (32K / 128K)** | `0.225 s` / `0.381 s` | `0.181 s` / `0.217 s` | `0.193 s` / `0.221 s` | **`0.006 s` / `0.006 s`** |
| **SparkDash Prose decode (C1 / C4)** | **63.5 / 134.4 tok/s** | 58.3 / 125.0 tok/s | 55.6 / 118.4 tok/s | 41.2 / 77.2 tok/s |
| **SparkDash JSON decode (C1 / C4)** | **80.8 / 139.9 tok/s** | 65.7 / 127.6 tok/s | 62.6 / 125.0 tok/s | 49.6 / 79.4 tok/s |
| **SparkDash Fixed QA (30 items)** | 28/30 | 28/30 | 28/30 | 28/30 |
| **Real 45K doc cold TTFT (rate)** | `17.97 s` (`2,525 tok/s`)* | `17.99 s` (`2,523 tok/s`) | **`8.14 s` (`5,576 tok/s`)** | `16.39 s` (`2,769 tok/s`) |
| **Real 45K doc warm TTFT** | `0.52 s`* | `0.50 s` | **`0.40 s`** | `0.79 s` |
| **Real 2-turn tool wall (median)** | `2.14 s`* | **`1.48 s`** | **`1.49 s`** | `3.44 s` |
| **Real 4-session batch wall (median)** | `84.85 s`* | `40.26 s` | **`21.72 s`** | `44.93 s` |
| **Real accuracy (36 docs / 18 tools)** | 36/36 · 17/18 | 36/36 · 17/18 | **36/36 · 18/18** | 36/36 · 13/18† |

\* Mia v1.5.2 real-workflow numbers were captured while ordinary serving traffic shared the live lane; the other three arms ran completely isolated on drained GPUs.
† All 5 `ds41-fast` tool misses invoked the right tool and computed the right answer, but wrapped the final JSON in explanatory prose or markdown code fences instead of raw JSON.

---

## Key takeaways

1. **Synthetic filler hides NVMe offload penalties on 2× Spark:** On repetitive `SparkDash` filler words, `ds41-fast` v0.20.0 stays largely inside its 271 RAM-resident experts (`7,775 tok/s` raw at 128K). On real 45K technical documentation, diverse routing triggers constant NVMe reads (`2,090 GiB` on node 0 + `2,110 GiB` on node 1 = **`4.2 TB`** across 14 minutes), collapsing real prefill by **−64%** to `2,769 tok/s`. ArcFlash Quality (all EXL3 weights in RAM) drops only **−9%** (`6,161 → 5,576 tok/s`).
2. **CUDA 13.5 would help `ds41-fast` (~+18–25%), but does not flip the 2× Spark winner:** Upstream `ds41-fast` benchmarks use CUDA `13.5.79` + driver `R595` (`libcublasLt 13.11.0.59`), whereas this host runs driver `580.178.04` (CUDA `13.0`). Even projecting a generous +25% across every `ds41-fast` metric still leaves real 45K doc prefill (~`3.5K` vs `5.6K`), C4 decode (~`98` vs `125 tok/s`), and 4-session batch wall (~`36 s` vs `21.7 s`) behind ArcFlash Quality.
3. **Memory page sorting (`DS41_PAGE_KINDS=1`) works when Linux pages separate cleanly:** On node 0's 89.3 GiB expert slab, `ds41-fast` sorted `44,672` 2 MiB pages in `5.73 s` (`3.5 sd` latency separation, `16.89` vs `18.48 µs`), lifting random slab bandwidth from `229` to **`245.1 GB/s`** (+7%). On node 1 it declined to sort (`too few pages are certain`, `234.6 GB/s`). On TP2, NVMe offload remains the dominant bottleneck.
4. **Unpruned EXL3 (`6/6` experts) closed the quality gap:** Native weights did not beat EXL3 on SparkDash Fixed QA (`28/30` across all four arms) or 45K doc QA (`36/36` across all four), while unpruned ArcFlash Quality achieved `18/18` on strict raw-JSON tool workflows.

---

## Repository layout

- [`benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/`](benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md) — Detailed four-arm TP2 study and sanitized machine-readable JSON receipts (`data/`).
- [`scripts/sparkdash_replay.py`](scripts/sparkdash_replay.py) — Standalone replay client for pinned `MiaAI-Lab/sparkDash` prompt constants + exact warm-prefix repeats (no dashboard install required).

## Credits & License

Benchmark prompts and context filler originate from [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (Apache-2.0); see [`NOTICE`](NOTICE). Upstream inference stacks credited to [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [`wojo/ArcFlash`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark), [`jayleaton`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark), and [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast). Content in this repository is licensed under the [MIT License](LICENSE).
