"""
Task: generate
==============
Generate explanations for Vietnamese idioms and proverbs using either
an open-source model (via vLLM) or an API model (OpenAI / Gemini).

Outputs a CSV with a new column:
    <model_tag>_<zero_shot|few_shot>_explanation
"""

import os
import sys
import time

import pandas as pd
from tqdm import tqdm

from vivid.constants import GEMINI_BASE_URL
from vivid.prompts import build_zero_shot_message, build_few_shot_message
from vivid.utils import (
    is_api_model,
    safe_model_name,
    timestamp,
    ensure_results_dir,
    print_section,
)


def run_generate(args):
    """Entry point called by vivid_eval.py for the `generate` subcommand."""
    print_section(f"GENERATE  |  model={args.model}  |  prompt={args.prompt}")

    df = pd.read_csv(args.dataset)
    model_tag = safe_model_name(args.model)
    col_name = f"{model_tag}_{args.prompt.replace('-', '_')}_explanation"

    # Resume support: skip rows already computed
    if col_name not in df.columns:
        df[col_name] = None

    todo_idx = df[df[col_name].isna()].index.tolist()
    print(f"  Dataset : {len(df)} rows  |  To process: {len(todo_idx)}")

    if len(todo_idx) == 0:
        print("  All rows already completed — nothing to do.")
    elif is_api_model(args.model):
        _generate_api(df, todo_idx, col_name, args)
    else:
        _generate_vllm(df, todo_idx, col_name, args)

    # ── Save ──────────────────────────────────────────────────────────────────
    results_dir = ensure_results_dir(args.results_dir)
    out_csv = results_dir / f"generate_{model_tag}_{args.prompt}_{timestamp()}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  ✓ Saved → {out_csv}")

    # ── Sample preview ────────────────────────────────────────────────────────
    sample = df[[c for c in ["phrase", col_name] if c in df.columns]].dropna().head(3)
    print("\n  Sample outputs:")
    for _, row in sample.iterrows():
        phrase = row.get("phrase", "")
        expl = str(row.get(col_name, ""))[:120]
        print(f"    [{phrase}]\n    → {expl}...\n")

    return str(out_csv), col_name


# ── vLLM (open-source) ────────────────────────────────────────────────────────

def _generate_vllm(df, todo_idx, col_name, args):
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("  ERROR: vllm not installed.  Run: pip install vllm")
        sys.exit(1)

    print(f"  Loading vLLM model: {args.model}")
    model = LLM(
        model=args.model,
        tensor_parallel_size=getattr(args, "tensor_parallel", 1),
        gpu_memory_utilization=getattr(args, "gpu_memory_util", 0.85),
        dtype=getattr(args, "dtype", "auto"),
        max_model_len=getattr(args, "max_model_len", None),
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    phrases = df.loc[todo_idx, "phrase"].tolist()
    messages = [
        build_zero_shot_message(p) if args.prompt == "zero-shot"
        else build_few_shot_message(p)
        for p in phrases
    ]

    batch_size = args.batch_size
    for b_start in range(0, len(messages), batch_size):
        batch_msgs = messages[b_start: b_start + batch_size]
        batch_idx  = todo_idx[b_start: b_start + batch_size]
        outputs = model.chat(
            messages=batch_msgs,
            sampling_params=sampling_params,
            use_tqdm=True,
        )
        for df_idx, output in zip(batch_idx, outputs):
            df.loc[df_idx, col_name] = output.outputs[0].text.strip()


# ── API (OpenAI / Gemini) ─────────────────────────────────────────────────────

def _generate_api(df, todo_idx, col_name, args):
    try:
        from openai import OpenAI
    except ImportError:
        print("  ERROR: openai not installed.  Run: pip install openai")
        sys.exit(1)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("  ERROR: No API key found.  Pass --api-key or set OPENAI_API_KEY.")
        sys.exit(1)

    if "gemini" in args.model.lower():
        client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
        args.max_tokens = 1000  # Gemini has a lower max tokens limit for chat completions
    else:
        client = OpenAI(api_key=api_key)

    print(f"  Using API model: {args.model}  ({len(todo_idx)} requests)")
    for df_idx in tqdm(todo_idx, desc="API calls"):
        phrase = df.loc[df_idx, "phrase"]
        messages = (
            build_zero_shot_message(phrase) if args.prompt == "zero-shot"
            else build_few_shot_message(phrase)
        )
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            df.loc[df_idx, col_name] = resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  API error at row {df_idx}: {e}")
            df.loc[df_idx, col_name] = None
        time.sleep(args.api_delay)
