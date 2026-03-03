"""
Task: discriminate
==================
Run multiple-choice classification tasks using the lm-evaluation-harness
(lm_eval) framework, for both API models and open-source vLLM models.

Two tasks:
  topic_labeling   — 7-way semantic theme classification
  pattern_labeling — multi-label linguistic complexity classification

topic.json and pattern.json are built automatically from VIVID_Dataset.csv
before each run (skipped if already present; use --rebuild-eval-data to force).

Results are parsed from lm_eval's JSON output and saved to the results dir.
"""

import json
import os
import subprocess
from pathlib import Path

from vivid.constants import GEMINI_BASE_URL, DISCRIMINATIVE_DIR, DEFAULT_DATASET
from vivid.build_eval_data import build_discriminative_data
from vivid.utils import (
    is_api_model,
    safe_model_name,
    timestamp,
    ensure_results_dir,
    print_section,
)


def run_discriminate(args):
    """Entry point called by vivid_eval.py for the `discriminate` subcommand."""

    # ── Step 0: build / refresh topic.json and pattern.json ──────────────────
    dataset_path  = getattr(args, "dataset", DEFAULT_DATASET)
    force_rebuild = getattr(args, "rebuild_eval_data", False)
    build_discriminative_data(dataset_path, DISCRIMINATIVE_DIR, force=force_rebuild)

    tasks = []
    if args.task in ("topic", "both"):
        tasks.append("topic_labeling")
    if args.task in ("pattern", "both"):
        tasks.append("pattern_labeling")

    all_summaries = {}
    for task in tasks:
        print_section(f"DISCRIMINATE  |  task={task}  |  model={args.model}")
        summary = _run_single_task(task, args)
        all_summaries[task] = summary

    # ── Print combined summary ────────────────────────────────────────────────
    print_section("Discriminative Evaluation — Final Summary")
    for task, summary in all_summaries.items():
        print(f"\n  Task : {task}")
        for k, v in summary.items():
            print(f"    {k:<30} {v}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    results_dir = ensure_results_dir(args.results_dir)
    out_json = (
        results_dir
        / f"discriminate_{safe_model_name(args.model)}_{args.task}_{timestamp()}.json"
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"model": args.model, "results": all_summaries},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n  ✓ Saved → {out_json}")
    return all_summaries


# ── Internal helpers ──────────────────────────────────────────────────────────

def _build_lm_eval_cmd(task: str, args) -> list:
    """
    Construct the lm_eval CLI command.

    API models  → --model openai-chat-completions
    Open-source → --model vllm  (with tensor-parallel, dtype, etc.)
    """
    cmd = [
        "lm_eval",
        "--include_path", DISCRIMINATIVE_DIR,
        "--tasks",        task,
        "--apply_chat_template",
        "--output_path",  args.results_dir,
        "--log_samples",
    ]

    model_lower = args.model.lower()

    # ── API: OpenAI / Claude ──────────────────────────────────────
    if any(x in model_lower for x in ["gpt", "claude"]):
        cmd += [
            "--model",      "openai-chat-completions",
            "--model_args", f"model={args.model}",
        ]

    # ── API: Gemini ───────────────────────────────────────────────
    # Note: lm_eval does not support google-genai natively.
    # Gemini discriminative eval always uses the OpenAI-compatible
    # REST endpoint regardless of how generate/judge are configured.
    elif "gemini" in model_lower:
        cmd += [
            "--model",      "openai-chat-completions",
            "--model_args", f"model={args.model},base_url={GEMINI_BASE_URL}/chat/completions",
        ]

    # ── Open-source via vLLM ──────────────────────────────────────
    else:
        tensor_parallel = getattr(args, "tensor_parallel", 1)
        gpu_memory      = getattr(args, "gpu_memory_util", 0.85)
        dtype           = getattr(args, "dtype", "auto")
        max_len         = getattr(args, "max_model_len", None)

        model_args = (
            f"pretrained={args.model},"
            f"tensor_parallel_size={tensor_parallel},"
            f"gpu_memory_utilization={gpu_memory},"
            f"dtype={dtype}"
        )
        if max_len:
            model_args += f",max_model_len={max_len}"

        cmd += ["--model", "vllm", "--model_args", model_args]

        # batch size only makes sense for local inference
        batch = getattr(args, "batch_size", 32)
        cmd += ["--batch_size", str(batch)]

    # ── Few-shot ──────────────────────────────────────────────────
    num_fewshot = getattr(args, "num_fewshot", 3)
    cmd += ["--num_fewshot", str(num_fewshot)]

    return cmd


def _run_single_task(task: str, args) -> dict:
    cmd = _build_lm_eval_cmd(task, args)
    print(f"\n  Command:\n  {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        if result.returncode != 0:
            print(f"  WARNING: lm_eval exited with code {result.returncode}")
    except FileNotFoundError:
        print("  ERROR: lm_eval not found.  Run: pip install lm-eval")
        return {"error": "lm_eval not installed"}

    return _parse_lm_eval_results(args.results_dir, task)


def _parse_lm_eval_results(results_dir: str, task: str) -> dict:
    """
    Find the most recently written lm_eval results JSON and extract
    the exact-match accuracy for the given task.
    """
    results_path = Path(results_dir)
    candidates = sorted(
        results_path.glob("**/*results*.json"),
        key=os.path.getmtime,
        reverse=True,
    )
    if not candidates:
        return {"note": "Results file not found — check lm_eval output manually."}

    latest = candidates[0]
    try:
        with open(latest) as f:
            data = json.load(f)
        task_results = data.get("results", {}).get(task, {})
        exact_match = task_results.get(
            "exact_match,none",
            task_results.get("exact_match", "N/A"),
        )
        return {
            "exact_match"  : exact_match,
            "results_file" : str(latest),
        }
    except Exception as e:
        return {"parse_error": str(e), "results_file": str(latest)}