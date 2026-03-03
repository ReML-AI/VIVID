"""
Shared utility functions: formatting, file helpers, model detection.
"""

import os
import re
from datetime import datetime
from pathlib import Path


# ── Model helpers ─────────────────────────────────────────────────────────────

def is_api_model(model: str) -> bool:
    """Return True if the model ID refers to a cloud API (not local vLLM)."""
    return any(m in model.lower() for m in ["gpt", "gemini", "claude"])


def safe_model_name(model: str) -> str:
    """Convert a model ID to a filesystem-safe string."""
    return model.replace("/", "_").replace(".", "-")


# ── File helpers ──────────────────────────────────────────────────────────────

def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_results_dir(results_dir: str) -> Path:
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── Text helpers ──────────────────────────────────────────────────────────────

def extract_number(text: str):
    """Extract the first number from a string. Returns int or float, or None."""
    match = re.search(r'\d+\.?\d*', str(text))
    if match:
        val = match.group()
        return int(val) if val.isdigit() else float(val)
    return None


# ── Terminal formatting ───────────────────────────────────────────────────────

def print_section(title: str):
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_summary_table(data: dict, title: str = "Results Summary"):
    print_section(title)
    max_key = max(len(k) for k in data.keys()) + 2
    for k, v in data.items():
        if isinstance(v, float):
            print(f"  {k:<{max_key}} {v:.4f}")
        else:
            print(f"  {k:<{max_key}} {v}")
    print()


def print_score_distribution(valid_scores):
    """Print a bar-chart distribution of judge scores to the terminal."""
    print("  Score distribution:")
    dist = valid_scores.value_counts().sort_index()
    total = len(valid_scores)
    for score_val, count in dist.items():
        bar = "█" * int(count / total * 40)
        print(f"    {int(score_val)}/5  {bar}  {count}")
    print()
