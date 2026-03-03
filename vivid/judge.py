"""
Task: judge
===========
Score model-generated explanations using GPT-4.1 as an aspect-based judge
(Cohen's κ = 0.792 vs. human annotators).

Reads a CSV produced by `generate`, adds a `<col>_score` column,
and writes both an updated CSV and a JSON summary to the results directory.
"""

import json
import os
import sys
import time

import pandas as pd
from tqdm import tqdm

from vivid.prompts import build_judge_prompt
from vivid.utils import (
    extract_number,
    safe_model_name,
    timestamp,
    ensure_results_dir,
    print_section,
    print_summary_table,
    print_score_distribution,
)


def run_judge(args):
    """Entry point called by vivid_eval.py for the `judge` subcommand."""
    print_section(f"JUDGE  |  input={args.input}  |  col={args.model_col}")

    try:
        from openai import OpenAI
    except ImportError:
        print("  ERROR: openai not installed.  Run: pip install openai")
        sys.exit(1)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("  ERROR: No API key found.  Pass --api-key or set OPENAI_API_KEY.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    df = pd.read_csv(args.input)

    score_col = args.model_col.replace("_explanation", "_score")
    if score_col not in df.columns:
        df[score_col] = None

    # Resume support: only score rows that haven't been scored yet
    todo_idx = df[df[score_col].isna()].index.tolist()
    print(f"  Rows to score: {len(todo_idx)} / {len(df)}")

    errors = 0
    for df_idx in tqdm(todo_idx, desc="Judging"):
        row = df.loc[df_idx]
        phrase       = row.get("phrase", "")
        ground_truth = row.get("ground_truth_explanation", "")
        llm_output   = row.get(args.model_col, "")

        if pd.isna(llm_output) or str(llm_output).strip() == "":
            df.at[df_idx, score_col] = -1
            continue

        prompt = build_judge_prompt(
            str(phrase), str(ground_truth), str(llm_output)
        )
        try:
            resp = client.chat.completions.create(
                model=args.judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            answer = resp.choices[0].message.content
            score = extract_number(answer)
            df.at[df_idx, score_col] = int(score) if score is not None else -1
        except Exception as e:
            print(f"  Judge error at row {df_idx}: {e}")
            df.at[df_idx, score_col] = -1
            errors += 1

        time.sleep(args.api_delay)

    # ── Compute summary ───────────────────────────────────────────────────────
    valid_scores = df[score_col][df[score_col] >= 0]

    summary = {
        "Model column"     : args.model_col,
        "Judge model"      : args.judge_model,
        "Total rows"       : len(df),
        "Scored rows"      : len(valid_scores),
        "Errors / skipped" : errors,
        "Mean score"       : round(float(valid_scores.mean()), 4)   if len(valid_scores) else "N/A",
        "Median score"     : round(float(valid_scores.median()), 4) if len(valid_scores) else "N/A",
        "Score 0 (%)"      : f"{(valid_scores == 0).mean()*100:.1f}%" if len(valid_scores) else "N/A",
        "Score 5 (%)"      : f"{(valid_scores == 5).mean()*100:.1f}%" if len(valid_scores) else "N/A",
    }

    # ── Print to terminal ─────────────────────────────────────────────────────
    print_summary_table(summary, "Judge Results Summary")
    if len(valid_scores):
        print_score_distribution(valid_scores)

    # ── Save outputs ──────────────────────────────────────────────────────────
    results_dir = ensure_results_dir(args.results_dir)
    slug = safe_model_name(args.model_col)

    out_csv = results_dir / f"judge_{slug}_{timestamp()}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  ✓ Saved CSV  → {out_csv}")

    out_json = results_dir / f"judge_{slug}_{timestamp()}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved JSON → {out_json}")

    return str(out_csv), summary
