# DeepSeek-V4.1-Flash-1214 on 2× DGX Spark (TP=2) — Four-Arm Comparison (2026-12-27)

Matched comparison of four two-Spark serving builds on identical hardware, identical `SparkDash` prompt/salt inputs, and identical realistic document + tool-calling workflows.

**Key takeaways:**
- [**`ArcFlash@v1.4.0` Quality**](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.4.0) (EXL3 `2.92 bpw`, unpruned `6/6` experts) achieved the fastest real-document prefill (`8.14 s` / `5,576 tok/s`), fastest 4-session concurrent workflow batch (`21.72 s`), and highest strict tool-call accuracy (`18/18`), outperforming `Mia@v1.5.2`, `Mia@v1.6.1`, and `ds41-fast@v0.20.0`.
- **Synthetic vs real gap under NVMe offload:** `ds41-fast@v0.20.0` led repetitive SparkDash 128K filler (`7,775 tok/s`, `6 ms` warm exact repeat) but dropped **−64%** on real 45K technical docs (`2,769 tok/s`) while reading `4.2 TB` across both internal NVMe drives in 14 minutes (`0.0000 GiB` USB-C I/O); all-in-RAM `ArcFlash@v1.4.0` Quality dropped only **−9%** (`6,161 → 5,576 tok/s`).
- **Unpruned EXL3 (`6/6`) vs `Mia@v1.6.1`:** `Mia@v1.6.1` defaults (`PF_MOE_FP8=0`, `PF_4K=0`, `EXPERT_TOPP=0.85`) matched `Mia@v1.5.2` on real prefill (`2,523 tok/s`) and missed `1/18` tool workflows, whereas `ArcFlash@v1.4.0` Quality ran `2.2×` faster on real prefill and passed `18/18` tools.

## Tested builds & exact provenance

| Arm | Upstream repo & commit | Engine / Library | Weights revision | Key settings |
|---|---|---|---|---|
| **`Mia@v1.5.2`** (`mia-v152`) | [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) @ [`f8a36308`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/commit/f8a363081c04248f061b7432c17afa0036156c00) | [TensorFold](https://github.com/ashhart/TensorFold) [`83b5b7f1`](https://github.com/ashhart/TensorFold/commit/83b5b7f186570f74066f31454b43f499d54a8628) + Mia `0001–0118`, CUDA 13.3 | [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/d6b31baf100cc5952ca854a1111f7bbf0bf7545f) (`d6b31baf`) | `VISION=1`, `EXPERT_TOPP=0.85`, 512K ctx/pool, 4 slots |
| **`Mia@v1.6.1`** (`mia-v161`) | [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) @ [`1035d447`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/commit/1035d447827b390a0c5e188dbb744d1b74265940) | [TensorFold](https://github.com/ashhart/TensorFold) [`83b5b7f1`](https://github.com/ashhart/TensorFold/commit/83b5b7f186570f74066f31454b43f499d54a8628) + Mia `0001–0135`, CUDA 13.3 | Same (`d6b31baf`) | `VISION=0`, `EXPERT_TOPP=0.85`, `PF_MOE_FP8=0`, `PF_4K=0`, 512K ctx/pool, 4 slots |
| **`ArcFlash@v1.4.0` Quality** (`arcflash-v140-quality`) | [wojo/ArcFlash-DSV41-1214-4M-2x-Spark](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark) @ [`e6f7652c`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/e6f7652cc5c463071b9a9103015c9864923e64f3) (build [`28bd4787`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/commit/28bd4787592c0d6a6491c39e97b2e481f6164c42)) | [TensorFold](https://github.com/ashhart/TensorFold) [`1ce28b96`](https://github.com/ashhart/TensorFold/commit/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e) + 268 ArcFlash patches (offline build on CUDA 13.3 base) | Same (`d6b31baf`; model files byte-identical to ArcFlash's cited revision) | `VISION=0`, `PROFILE=quality` (**unpruned 6/6 experts**), `PF_8K=1`, `GM_FP8_V2=1`, 512K ctx/pool, 4 slots |
| **`ds41-fast@v0.20.0`** (`majewski-v020`) | [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast) @ [`e80eba71`](https://github.com/knapcio/ds41-fast/commit/e80eba71dc566b686291b5d8e519dbf874ccdc0e) | `ds41-serve-v0.20.0-linux-arm64` (`ada73697`) + `libds41_fast-v0.20.0-sm121a-cuda130.so` (`f9d1675a`) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) (`8108c1f4`) | `--no-vision`, `DS41_PAGE_KINDS=1`, `DS41_TP2_AVG_CAP=260` (effective `271/384` resident experts/layer with workspace loan), 4M KV / 1M ctx / 16 slots, 100% internal NVMe |

---

## Hardware, storage & clock telemetry

- **Nodes:** 2× ASUS GX10 (NVIDIA GB10 `sm_121`, 128 GB unified RAM, 1 TB internal NVMe each)
- **Fabric:** 1× 200G QSFP56 DAC, dual PCIe Gen5 x4 RoCEv2 rails (`rocep1s0f0` + `roceP2p1s0f0`, MTU 9000, GID index 3)
- **OS / Driver:** Ubuntu 24.04 ARM64, kernel `7.0.0-1019-nvidia-64k`, NVIDIA driver `580.178.04` (CUDA `13.0`), `vm.watermark_boost_factor=0`
- **GPU clocks (no clock cap active):**
  - `Mia@v1.5.2`: `2,437 MHz` (node 0) / `2,470 MHz` (node 1)
  - `Mia@v1.6.1`: `2,431 MHz` (node 0) / `2,450 MHz` (node 1)
  - `ArcFlash@v1.4.0` Quality: `2,444 MHz` (node 0) / `2,476 MHz` (node 1)
  - `ds41-fast@v0.20.0`: `2,470 MHz` (node 0) / `2,483 MHz` (node 1)
- **Zero USB-C I/O during inference:** All TensorFold Engram tables live on internal NVMe, and all 10 `ds41-fast` rank files per node (`~240 GiB`/node: `rank<r>.ds41`, `rank<r>.experts.bin`, `engram_L1_rank<r>.bin`, `engram_L14_rank<r>.bin`, `ds41_cert_int8_head_rank<r>.bin`, manifests, tokenizer) were staged and SHA-256 verified on each Spark's internal NVMe before the run. Block device counters (`/sys/block/sda/stat` and `/sys/block/nvme0n1/stat`) confirmed **`0.0000 GiB`** USB-C I/O and **`2,090.1 GiB` (node 0) + `2,109.9 GiB` (node 1)** internal NVMe reads during the 14-minute `ds41-fast` benchmark.

---

## Methodology

### 1. Pinned SparkDash replay ([`scripts/sparkdash_replay.py`](../../scripts/sparkdash_replay.py))
- Source constants pinned to [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) @ `e9504e532b8b1c865bfe8314ee25dedd45d860a2` (verified by SHA-256 on every run; dashboard not installed).
- Shared salt across all four arms (`gx10-20261227-tp2-v1`):
  - **Cold prefill:** 3× 8K (`8,207` tok), 3× 32K (`32,783` tok), 2× 128K (`131,087` tok) salted filler prompts at `temperature=0`, thinking off, `max_tokens=8`, plus 3× tiny 16-token overhead calibration probes. Both raw (`prompt_tokens / ttft_s`) and overhead-adjusted rates reported.
  - **Warm exact repeat:** Immediate repeat of the first 32K and 128K prompts to measure actual prefix cache hits (`cached_tokens`) and warm TTFT.
  - **Decode:** 6 repetitions each of `C1` and `C4` on SparkDash's Prose and JSON prompts (`max_tokens=400`, `temperature=1.0`, `top_k=20`, `top_p=1.0`, thinking on, 32-token warmup; first-to-last token timing with server `completion_tokens - 1`).
  - **Fixed QA:** All 30 `QA_FIXED` items (`temperature=0`, `seed=1234`, thinking off), scored case-insensitively on exact literal match.

### 2. Realistic operator workflows (private operational corpus; aggregate metrics published)
- **Cold 45K document QA + warm follow-up:** `45,380`-token technical documentation prompt asking for a typed 4-key JSON object (no Markdown), followed by a second turn reusing the `45,376`-token prefix asking for a 3-key JSON object (`temperature=0`, thinking off).
- **2-turn tool workflow:** Deterministic OpenAI function-calling schema (`inspect_storage`), verifying exact tool arguments on turn 1 and exact arithmetic + typed JSON on turn 2.
- **Execution:** 6 serial document sessions + 6 serial tool sessions + 6 concurrent 4-session batches (`2× doc + 2× tool` in parallel) = `36` document turns and `18` tool workflows per arm.

---

## Detailed results

### Synthetic SparkDash replay

| Metric | `Mia@v1.5.2` (`VISION=1`) | `Mia@v1.6.1` (`VISION=0`) | `ArcFlash@v1.4.0` Q (`VISION=0`) | `ds41-fast@v0.20.0` (`VISION=0`, CUDA 13.0) |
|---|---:|---:|---:|---:|
| **8K cold TTFT / raw / adj** | `2.905 s` · `2,826` / `3,036` | `2.911 s` · `2,820` / `3,031` | **`1.666 s` · `4,926` / `5,612`** | `2.377 s` · `3,453` / `5,512` |
| **32K cold TTFT / raw / adj** | `10.529 s` · `3,114` / `3,174` | `10.543 s` · `3,110` / `3,171` | `5.409 s` · `6,061` / `6,299` | **`4.734 s` · `6,925` / `8,524`** |
| **128K cold TTFT / raw / adj** | `45.679 s` · `2,870` / `2,883` | `45.679 s` · `2,870` / `2,883` | `21.278 s` · `6,161` / `6,220` | **`16.861 s` · `7,775` / `8,208`** |
| **32K warm TTFT (cached)** | `0.225 s` (`32,768/32,783`) | `0.181 s` (`32,768/32,783`) | `0.193 s` (`32,768/32,783`) | **`0.006 s` (`32,783/32,783`)** |
| **128K warm TTFT (cached)** | `0.381 s` (`131,072/131,087`) | `0.217 s` (`131,072/131,087`) | `0.221 s` (`131,072/131,087`) | **`0.006 s` (`131,087/131,087`)** |
| **Prose decode C1 / C4 (tok/s)** | **63.48 / 134.38** | 58.33 / 124.95 | 55.62 / 118.44 | 41.16 / 77.23 |
| **JSON decode C1 / C4 (tok/s)** | **80.81 / 139.91** | 65.67 / 127.63 | 62.63 / 125.02 | 49.63 / 79.42 |
| **Fixed QA (30 items)** | 28/30 (`fixed-11`, `fixed-19`) | 28/30 (`fixed-11`, `fixed-19`) | 28/30 (`fixed-11`, `fixed-19`) | 28/30 (`fixed-19`, `fixed-29`) |

### Realistic 45K doc + tool workflows

| Metric | `Mia@v1.5.2` (shared load) | `Mia@v1.6.1` (isolated) | `ArcFlash@v1.4.0` Q (isolated) | `ds41-fast@v0.20.0` (isolated) |
|---|---:|---:|---:|---:|
| **Serial 45K doc cold TTFT** | `17.97 s` (`2,525 tok/s`) | `17.99 s` (`2,523 tok/s`) | **`8.14 s` (`5,576 tok/s`)** | `16.39 s` (`2,769 tok/s`) |
| **Drop vs synthetic 128K prefill** | `−12%` | `−12%` | **`−9%`** | **`−64%`** |
| **Serial 45K doc warm TTFT** | `0.52 s` | `0.50 s` | **`0.40 s`** | `0.79 s` |
| **Serial 2-turn tool wall** | `2.14 s` | **`1.48 s`** | **`1.49 s`** | `3.44 s` |
| **4-session concurrent batch wall** | `84.85 s` | `40.26 s` | **`21.72 s`** | `44.93 s` |
| **Document QA passed** | 36/36 | 36/36 | **36/36** | 36/36 |
| **Strict tool workflows passed** | 17/18 | 17/18 | **18/18** | 13/18 |

---

## Notable runtime observations

- **Memory page sorting (`DS41_PAGE_KINDS=1` on `ds41-fast@v0.20.0`):**
  - Node 0 expert slab (`89.3 GiB`): sorted `44,672` 2 MiB pages in `5.73 s` (`22,583` kind 1, `22,057` kind 2, `32` unknown; humps `3.5 sd` apart at `16.89` vs `18.48 µs`), raising random slab bandwidth from `229` to **`245.1 GB/s`** (+7%).
  - Node 1 expert slab (`89.1 GiB`): aborted with `too few pages are certain` despite `3.5 sd` hump separation (`234.6 GB/s` unsorted). Neither node's dense weights slab sorted.
- **`DS41_TP2_AVG_CAP` on a gateway-hosting Spark:** `DS41_TP2_AVG_CAP=auto` selected `270` experts/layer and missed node 0's `3,584 MiB` post-boot `MemAvailable` floor by `224 MiB` because node 0 also hosts LiteLLM (~1.2 GiB). Setting `DS41_TP2_AVG_CAP=260` (effective `271/384` resident with workspace loan) booted cleanly in `73 s` with `4.7 GiB` (node 0) and `6.1 GiB` (node 1) free post-boot (`3.91 GiB` min free during peak load). Engram RAM cache remained clamped at `0 MiB` (`nvme-uring-7ms`).
- **CUDA 13.0 vs 13.5 caveat:** `ds41-fast` ran `libds41_fast-v0.20.0-sm121a-cuda130.so` on driver `580.178.04`. Upstream's published TP2 numbers use `nvcc 13.5.79` + `libcublasLt 13.11.0.59` on driver `R595`, adding ~18–25% on compute-bound paths, which narrows the gap at C1 decode but does not remove the NVMe expert-offload wall on real multi-domain prompts.

## Machine-readable receipts (`data/`)

- [`data/2026-12-27_ds41f-mia-v152_sparkdash.json`](data/2026-12-27_ds41f-mia-v152_sparkdash.json)
- [`data/2026-12-27_ds41f-mia-v161_sparkdash.json`](data/2026-12-27_ds41f-mia-v161_sparkdash.json) · [`data/2026-12-27_ds41f-mia-v161_real-workflows.json`](data/2026-12-27_ds41f-mia-v161_real-workflows.json)
- [`data/2026-12-27_ds41f-arcflash-v140-quality_sparkdash.json`](data/2026-12-27_ds41f-arcflash-v140-quality_sparkdash.json) · [`data/2026-12-27_ds41f-arcflash-v140-quality_real-workflows.json`](data/2026-12-27_ds41f-arcflash-v140-quality_real-workflows.json)
- [`data/2026-12-27_ds41f-majewski-v020_sparkdash.json`](data/2026-12-27_ds41f-majewski-v020_sparkdash.json) · [`data/2026-12-27_ds41f-majewski-v020_real-workflows.json`](data/2026-12-27_ds41f-majewski-v020_real-workflows.json)
