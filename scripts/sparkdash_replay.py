"""Run pinned SparkDash prompts locally without installing its dashboard.

Prompt strings and the context filler are from MiaAI-Lab/sparkDash (Apache-2.0);
source.json contains the revision and per-file hashes. This client requires
actual API usage counts and adds an exact-repeat warm-prefix check.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import threading
import time
from urllib.request import Request, urlopen


def source(path, manifest):
    raw = (Path(__file__).parent / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"][path]:
        raise ValueError(f"SparkDash source hash mismatch: {path}")
    return raw.decode()


def input_texts(manifest):
    catalog = source("src/shared/llmPrompts.js", manifest)
    filler = source("server/collectors/contextFill.js", manifest)
    quoted = r'"(?:[^"\\]|\\.)*"'
    prose = re.search(r"export const DECODE_PROSE_PROMPT\s*=\s*(.*?);", catalog, re.S)[1]
    structural = re.search(r"export const STRUCTURAL_PROMPTS\s*=\s*\[\s*(" + quoted + ")", catalog)[1]
    words = re.search(r"const FILLER_WORDS\s*=\s*(" + quoted + ")", filler)[1]
    return {
        "prose": "".join(json.loads(chunk) for chunk in re.findall(quoted, prose)),
        "json": json.loads(structural),
    }, json.loads(words).split(" ")


def fixed_qa(manifest):
    suite = source("server/collectors/qualitySuite.js", manifest)
    rows = re.search(r"^const QA_FIXED = \[\n(.*?)^\];", suite, re.M | re.S)[1]
    seed = int(re.search(r"^export const REQUEST_SEED = (\d+);", suite, re.M)[1])
    for index, line in enumerate(rows.splitlines(), 1):
        prompt, answers, budget, *_ = json.loads(line.strip().removesuffix(","))
        yield f"fixed-{index:02d}", prompt, answers, max(budget, 256), seed


def literal_answer(text):
    return " ".join(text.casefold().strip().strip(".").split())


def prefill_prompt(size, salt, words):
    header = f"[prefill-bench {salt}]\nIgnore the filler below. Reply with the single word OK.\n"
    footer = "\nReply OK."
    reserve = max(1, (len(header + footer) + 2) // 4)
    state = 0x2545F491
    filler = []
    for _ in range(max(1, max(8, size) - reserve)):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        filler.append(words[(state >> 8) % len(words)])
    return header + " " + " ".join(filler) + footer


def send(args, prompt, max_tokens, prefill=False, barrier=None, qa_seed=None):
    thinking = args.thinking and not prefill and qa_seed is None
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0 if prefill or qa_seed is not None else args.temperature,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "thinking": thinking,
            "thinking_mode": "enabled" if thinking else "disabled",
        },
    }
    if qa_seed is not None:
        body["seed"] = qa_seed
    if args.top_k is not None and not prefill and qa_seed is None:
        body["top_k"] = args.top_k
    req = Request(args.url.rstrip("/") + "/v1/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"content-type": "application/json", "user-agent": "dgx-sparkdash-replay/1"})
    if barrier:
        barrier.wait()
    started = time.perf_counter()
    times, answer, reason = [], [], []
    usage, finish = {}, None
    with urlopen(req, timeout=360) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            frame = json.loads(data)
            if frame.get("error"):
                raise ValueError("Stream returned an error")
            usage = frame.get("usage") or usage
            for choice in frame.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if content or reasoning:
                    times.append(time.perf_counter())
                    answer.append(content)
                    reason.append(reasoning)
    if not times or not finish or not isinstance(usage.get("completion_tokens"), int):
        raise ValueError("Response lacked a timed completion or server token counts")
    tokens = usage["completion_tokens"]
    visible = "".join(answer)
    result = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "ttft_s": times[0] - started, "first_s": times[0], "last_s": times[-1],
        "wall_s": time.perf_counter() - started,
        "max_chunk_gap_s": max((b - a for a, b in zip(times, times[1:])), default=0),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": tokens, "decode_tokens": max(0, tokens - 1), "finish": finish,
        "reply_sha256": hashlib.sha256(visible.encode()).hexdigest(),
        "reasoning_returned": any(reason),
    }
    if qa_seed is not None:
        result["answer"] = visible
    return result


def request_group(args, prompts):
    barrier = threading.Barrier(len(prompts))
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        jobs = [pool.submit(send, args, prompt, 400, False, barrier) for prompt in prompts]
        rows = [job.result() for job in jobs]
    seconds = max(row["last_s"] for row in rows) - min(row["first_s"] for row in rows)
    return {"rows": rows,
            "aggregate_tok_s": sum(row["decode_tokens"] for row in rows) / seconds if seconds > 0 else None}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Root of a local OpenAI-compatible HTTP endpoint")
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top-k", type=int, default=20, help="Match SparkDash TensorFold sampling on all arms")
    parser.add_argument("--salt", required=True, help="Unique for each full replay; repeat across fresh arms")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    if args.output.exists() or args.output.with_suffix(".partial.json").exists():
        parser.error("choose an unused receipt path")
    manifest = json.loads(Path(__file__).with_name("source.json").read_text())
    prompts, words = input_texts(manifest)
    raw = {
        "source": manifest, "started_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "temperature": args.temperature, "thinking": args.thinking,
        "top_k": args.top_k, "max_decode_tokens": 400, "salt": args.salt,
        "decode": [], "prefill": [],
    }
    def save():
        scratch = args.output.with_suffix(".partial.json")
        scratch.write_text(json.dumps(raw, indent=2) + "\n")
        scratch.replace(args.output)
    send(args, prefill_prompt(512, f"{args.salt}-warmup", words), 8, True)
    calibration = [send(args, prefill_prompt(16, f"{args.salt}-tiny-{i}", words), 8, True)
                   for i in range(3)]
    raw["prefill_calibration"] = calibration
    overhead = statistics.median(row["ttft_s"] for row in calibration)
    for size, repeat in [(8192, 3), (32768, 3), (131072, 2)]:
        for i in range(repeat):
            content = prefill_prompt(size, f"{args.salt}-{size}-{i}", words)
            cold = send(args, content, 8, True)
            cached = cold["cached_tokens"]
            new_tokens = (cold["prompt_tokens"] - cached
                          if cold["prompt_tokens"] is not None and cached is not None else None)
            cold["prompt_tokens_per_ttft_s"] = (
                cold["prompt_tokens"] / cold["ttft_s"] if cold["prompt_tokens"] is not None else None)
            cold["new_tokens_per_ttft_s"] = new_tokens / cold["ttft_s"] if new_tokens else None
            adjusted = cold["ttft_s"] - min(overhead, cold["ttft_s"] * .5)
            cold["new_tokens_per_adjusted_ttft_s"] = new_tokens / adjusted if new_tokens else None
            warm = send(args, content, 8, True) if i == 0 and size >= 32768 else None
            raw["prefill"].append({"target_tokens": size, "cold": cold, "warm_exact_repeat": warm})
            save()
    for name, content in prompts.items():
        send(args, content, 32)
        for concurrency in (1, 4):
            group = ([content] if concurrency == 1 else
                     [f"Request ID: decode-{i + 1}\n{content}" for i in range(concurrency)])
            for i in range(args.reps):
                row = request_group(args, group)
                raw["decode"].append({"prompt": name, "concurrency": concurrency, "rep": i, **row})
                save()
    raw["quality"] = {"scoring": "literal answer, case-insensitive", "rows": []}
    for item, prompt, expected, budget, seed in fixed_qa(manifest):
        row = send(args, prompt, budget, qa_seed=seed)
        accepted = {literal_answer(answer) for answer in expected}
        row["passed"] = row["finish"] == "stop" and literal_answer(row["answer"]) in accepted
        raw["quality"]["rows"].append({"item": item, **row})
        save()
    raw["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    run()
