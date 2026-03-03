"""
Task: full-pipeline
===================
Convenience wrapper that runs `generate` then `judge` in one command,
passing the generate output CSV automatically into the judge step.
"""

import argparse

from vivid.generate import run_generate
from vivid.judge import run_judge
from vivid.utils import print_section, print_summary_table


def run_full_pipeline(args):
    """Entry point called by vivid_eval.py for the `full-pipeline` subcommand."""
    print_section("FULL PIPELINE — Generate → Judge")

    # ── Step 1: Generate ──────────────────────────────────────────────────────
    gen_csv, col_name = run_generate(args)

    # ── Step 2: Judge ─────────────────────────────────────────────────────────
    judge_args = argparse.Namespace(
        input       = gen_csv,
        model_col   = col_name,
        judge_model = args.judge_model,
        api_key     = args.api_key,
        api_delay   = args.api_delay,
        results_dir = args.results_dir,
    )
    _, summary = run_judge(judge_args)

    # ── Final summary ─────────────────────────────────────────────────────────
    print_section("FULL PIPELINE COMPLETE")
    print_summary_table(summary, "Final Pipeline Results")
