# ArcFlash@v1.7.1 live promotion and matched short-prose screen (2026-12-31)

Promotion and acceptance study on **2× NVIDIA DGX Spark (ASUS GX10, GB10 `sm_121`, 128 GB unified RAM each)** running driver `595.112.07`, kernel `7.0.0-1028-nvidia-64k` (`kho=off`), and [`ArcFlash@v1.7.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.7.1) on [Mia EXL3 `2.92 bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`d6b31baf`, unpruned `6/6` experts, `VISION=1` on the worker).

## Summary

- **Promoted:** `ArcFlash@v1.7.1` (`08dfe060`, 314 upstream patches on [TensorFold](https://github.com/ashhart/TensorFold) `1ce28b96`, plus GX10 launch hardening; optional GLP steering disabled with `GLP=0`) replaced the [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) rollback build on the live stock lane.
- **Matched C1/C4 ABBA screen (two independent starts per arm, 120 timed requests):** mean of start medians `63.58` vs `62.47 tok/s` at C1 (**`+1.78%`**) and `151.27` vs `148.90` aggregate tok/s at C4 (**`+1.59%`**). All `6/6` C1 token hashes matched; `19/24` C4 inputs matched across both stock controls and all starts, with `1/24` candidate variant absent from both controls.
- **Live activation:** drained with zero leases, modeld ensure at 14:17:02 PST, ready and acceptance-verified at 14:18:34 PST (**~92 s**). Both ranks and the worker vision sidecar run immutable image `sha256:786f1b048b02971c515636ef67e178b8ab06bc63daa3c1f9c0269e120dc9dbb6`.
- **Acceptance:** `391` returned on engine `:8011`, modeld `:8090`, and LiteLLM `:4000`; LiteLLM declared-tool schema round trip passed; worker-vision fixture answered `Red`.
- **Parser caveat:** Wojo `0309` fixes well-formed DSML calls to undeclared tools; with `tools` omitted or empty, malformed raw DSML still leaked in `12/12` candidate probes. Declared-tool round trip and explicit `tool_choice: "none"` passed in whole and streamed modes. This is a silent protocol failure from the client's view (HTTP 200 and `finish_reason: "stop"` with unusable text), not fixed by promotion.

## 1. Matched C1/C4 screen

Each start ran six fixed 256-token greedy C1 prompts and six independent four-stream batches of 256 tokens. Requests within one start are treated as repeated measurements of that start; the arm means below are across the two independent starts per arm.

| Workload | Stock start A | Candidate start A | Candidate start B | Stock start B | Mean of start medians | Change |
|---|---:|---:|---:|---:|---|---:|
| C1 decode (`tok/s`) | `62.58` | `63.40` | `63.75` | `62.36` | `62.47 → 63.58` | **`+1.78%`** |
| C4 aggregate (`tok/s`) | `149.28` | `151.26` | `151.27` | `148.53` | `148.90 → 151.27` | **`+1.59%`** |

- Start spread: C1 stock `0.36%`, candidate `0.55%`; C4 stock `0.51%`, candidate `0.01%`.
- Token parity: `6/6` C1 inputs matched across all starts; `19/24` C4 inputs matched across both stock controls and all starts; one C4 input produced a candidate variant absent from both controls. All `120/120` timed requests completed.
- Activation gates: candidate ranks logged L2 caps `6/10.75/12 MiB` at `200 GB/s` with PACK12 site-F tables, full-vocab Markov, tiled draft top-k, and parallel choice; stock logged `12 MiB` per site at `150 GB/s`. The closing stock start briefly crossed the graph-cache memory floor during warm-up and recovered after 26 eager steps.
- Scope: this screen compares the release bundle on short prose. It did not exercise the 96K single-writer path, isolate the L2 prefetch defaults, or repeat in reverse order.

## 2. Promotion activation

| Item | Value |
|---|---|
| Source | `wojo/ArcFlash-DSV41-1214-4M-2x-Spark` `08dfe06008312e81c38c59225e20d8987f677ff9`, local rebase `1e88fb9e23602349a761651c1c6cf8a356124a09`, TensorFold `1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`, 315 patches `0001..0292, 0294..0316` |
| Immutable image | `sha256:786f1b048b02971c515636ef67e178b8ab06bc63daa3c1f9c0269e120dc9dbb6` on both ranks and worker vision sidecar |
| Overlay digest | `7bcd3999480e9354d99fcc19b87345041182b6753bf2462842890b3d1ace753b` |
| Lane configuration | `PROFILE=quality`, `GLP=0`, `CONTEXT=POOL_TOKENS=524288`, `PARALLEL=4`, `32 GiB` session spill, vision on worker (`5 s` idle unload, data URLs only), prepared inputs mounted read-only with `TF_DSV41_PREPARED_WRITE=0` |
| Activation | modeld ensure 14:17:02 PST → ready and verified 14:18:34 PST (~92 s) |
| Smoke | `391` on direct `:8011`, modeld `:8090`, LiteLLM `:4000`; declared-tool schema PASS; vision fixture `Red` |

Boot evidence on both ranks included read-only prepared loads (`44` files, `100.2 GiB`, `0` written), PACK12 router gates and mHC mixers, PAGE_SORT (rank 0 `53,562` pages; rank 1 `54,266` pages), L2 prefetch `o 6.000 / f 10.750 / x 12.000 MiB` paced at `200 GB/s`, and full-vocab Markov with draft top-k and `CHOOSE=par`.

Recorded warnings and limits: rank 0 logged `CQSP-64 unavailable or outside the memory budget, keeping the original prefill` and `prefill workspace 2549 MiB exceeds rank budget (floor 2.00 GiB), using 2048 rows (fallback 1)`; rank 1 logged the 2,048-row prefill fallback warning. Worst serving-point reserve was `4.32 GiB` on rank 0 and `3.67 GiB` on rank 1 against a `1.8 GiB` hard floor.

## 3. Parser and client-visible behavior

| Condition | Result |
|---|---|
| `tools` absent or empty (whole + streamed) | `12/12` candidate probes leaked malformed raw DSML as assistant text; HTTP 200, `finish_reason: "stop"` |
| Well-formed call to undeclared tool with unrelated tool offered | Passed with Wojo `0309` (structured `mcp_read`) |
| Declared-tool schema round trip | Passed (non-streamed and streamed, including through LiteLLM) |
| Explicit `tool_choice: "none"` | Passed (no tool calls, raw markup suppressed) |

This is Byzantine-like from a client's perspective because the server reports success while returning text the agent cannot use as a tool call. Within the omitted/empty-tools condition it was fully reproducible in these probes; normal declared-tool requests passed. Production retry rates were not measured.

## 4. Rollback and open work

- Rollback: prior [`ArcFlash@v1.6.1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.6.1) image `sha256:77dc21f77…`, checkout, caches, and the saved lane configuration remain intact; restoring the saved config and ensuring the lane returns service.
- Open qualification work: 96K single-writer matched comparison, reverse-order BAAB repeat, L2-prefetch-default ablation on the accepted build, and a parser fix for malformed DSML with tools omitted or empty.

## Sanitized receipt

[`data/promotion.json`](data/promotion.json) records the matched-screen medians, image/config digests, activation timings and acceptance outcomes.
