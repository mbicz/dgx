# 2026-12-27 — DeepSeek-V4.1-Flash-1214 TP2 four-arm comparison

**Result:** Across the four tested two-Spark builds, [**ArcFlash `v1.4.0` Quality**](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.4.0) ([EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), unpruned 6/6 experts, `VISION=0`) achieved the fastest real-document prefill, fastest 4-session concurrent workflow batch, and highest tool-call accuracy (`18/18`), outperforming [Mia `v1.5.2`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/releases/tag/v1.5.2), [Mia `v1.6.1`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/releases/tag/v1.6.1), and [Majewski `ds41-fast` `v0.20.0`](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.0) ([native weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), CUDA 13.0). Serving remains on Mia `v1.5.2` (`VISION=1`).

**Full report & JSON receipts:** [`benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/`](../benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/README.md)

## Headline numbers (`2× GB10`, driver `580.178.04`, kernel `7.0.0-1019-nvidia-64k`, uncapped clocks)

| Condition / Metric | Mia v1.5.2 | Mia v1.6.1 | ArcFlash v1.4.0 Quality | Majewski `ds41-fast` v0.20.0 |
|---|---|---|---|---|
| **Vision** | ON (`VISION=1`) | OFF (`VISION=0`) | OFF (`VISION=0`) | OFF (`--no-vision`) |
| **Weights / pruning** | EXL3 2.92 bpw (`TOPP=0.85`) | EXL3 2.92 bpw (`TOPP=0.85`) | EXL3 2.92 bpw (**6/6 unpruned**) | **Original native** (`271/384` in RAM) |
| **CUDA / Runtime** | TF `83b5b7f1` / CUDA 13.3 | TF `83b5b7f1` / CUDA 13.3 | TF `1ce28b96` / CUDA 13.3 | `ds41-fast` v0.20.0 / **CUDA 13.0** |
| **SparkDash 128K cold** (raw / adj) | 2,870 / 2,883 | 2,870 / 2,883 | 6,161 / 6,220 | **7,775 / 8,208** |
| **Warm repeat TTFT (128K)** | `0.381 s` | `0.217 s` | `0.221 s` | **`0.006 s`** |
| **SparkDash Prose C1 / C4** | **63.5 / 134.4** | 58.3 / 125.0 | 55.6 / 118.4 | 41.2 / 77.2 |
| **SparkDash JSON C1 / C4** | **80.8 / 139.9** | 65.7 / 127.6 | 62.6 / 125.0 | 49.6 / 79.4 |
| **Real 45K doc cold TTFT (rate)** | `17.97 s` (`2,525`)* | `17.99 s` (`2,523`) | **`8.14 s` (`5,576`)** | `16.39 s` (`2,769`) |
| **Real 4-session batch wall** | `84.85 s`* | `40.26 s` | **`21.72 s`** | `44.93 s` |
| **Accuracy (QA / Docs / Tools)** | 28/30 · 36/36 · 17/18 | 28/30 · 36/36 · 17/18 | **28/30 · 36/36 · 18/18** | 28/30 · 36/36 · 13/18† |

\* Mia `v1.5.2` real workflows ran under shared serving load; the other three arms ran isolated on drained GPUs.
† All 5 `ds41-fast` tool misses invoked the right tool and computed the right answer, but wrapped JSON in prose or code fences.

## Why

- **Synthetic vs real gap under NVMe offload:** `ds41-fast` v0.20.0 flew on repetitive SparkDash filler (`7,775 tok/s`, `6 ms` exact-repeat cache hit) but dropped **−64%** on real 45K technical docs (`2,769 tok/s`) while reading **`4.2 TB`** across both internal NVMe drives in 14 minutes (`0.0000 GiB` USB-C I/O verified). ArcFlash Quality (all weights in RAM) dropped only **−9%** (`6,161 → 5,576 tok/s`).
- **CUDA 13.0 vs 13.5 caveat:** `ds41-fast` ran its CUDA `13.0` library on host driver `580.178.04` (upstream's published TP2 numbers use CUDA `13.5.79` + `R595`, worth roughly +18–25% on compute-bound paths). Even projecting +25% across every `ds41-fast` metric leaves real 45K doc reads, C4 decode, and 4-session batch wall time behind ArcFlash Quality, and avoids taking an out-of-band driver off the validated `7.0.0-1019-nvidia-64k` DGX OS stack.
- **`DS41_PAGE_KINDS=1`:** Sorted node 0's 89.3 GiB expert slab (`229 → 245.1 GB/s`, +7% in `5.73 s`), did not activate on node 1 (`too few pages are certain`, `234.6 GB/s`); NVMe offload remained the dominant TP2 bottleneck.
- **Unpruned EXL3 (`6/6`) vs Mia `v1.6.1`:** Mia `v1.6.1` stock defaults (`PF_MOE_FP8=0`, `PF_4K=0`, `EXPERT_TOPP=0.85`) matched `v1.5.2` on prefill (`2,523 tok/s` real) and missed `1/18` tool workflows, whereas ArcFlash Quality ran `2.2×` faster on real prefill and passed `18/18` tools.
