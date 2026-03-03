"""
build_eval_data.py
==================
Builds topic.json and pattern.json for lm_eval from VIVID_Dataset.csv.

Called automatically at the start of `discriminate` — you never need to
run this manually, but it can also be imported and called directly:

    from vivid.build_eval_data import build_discriminative_data
    build_discriminative_data(dataset_path, output_dir)

Dataset columns used
--------------------
  Idiom_Proverb                      — the phrase (input)
  Semantic_Theme                     — float 1.0–7.0  → topic correct_choice
  Linguistic_Complexity_Taxonomy_1-5 — float 0.0/1.0  → pattern correct_choice

Mapping (from VIVID_Semantic_Themes.csv / VIVID_Linguistic_Complexity_Taxonomys.csv)
-------------------------------------------------------------------------------------
  Semantic_Theme IDs : 1=Love, 2=Virtues, 3=Criticism, 4=Work and nature,
                       5=Society, 6=Life Lessons, 7=Others
  Taxonomy IDs       : 1=Only literal, 2=Sino-Vietnamese, 3=Uncommon vocab,
                       4=Folk knowledge-based, 5=Pragmatic nuances

  topic.json   correct_choice  → single string  e.g. "4"
  pattern.json correct_choice  → comma-separated ascending string  e.g. "1,3,5"
"""

import json
from pathlib import Path

import pandas as pd

# Taxonomy column index → trait ID (1-based, matching the YAML prompts)
_TAXONOMY_COLS = {
    "Linguistic_Complexity_Taxonomy_1": 1,
    "Linguistic_Complexity_Taxonomy_2": 2,
    "Linguistic_Complexity_Taxonomy_3": 3,
    "Linguistic_Complexity_Taxonomy_4": 4,
    "Linguistic_Complexity_Taxonomy_5": 5,
}


def build_discriminative_data(
    dataset_path: str,
    output_dir: str,
    force: bool = False,
) -> None:
    """
    Read VIVID_Dataset.csv and write topic.json + pattern.json to output_dir.

    Parameters
    ----------
    dataset_path : str
        Path to VIVID_Dataset.csv.
    output_dir : str
        Directory where topic.json and pattern.json will be written.
        This should be evaluation/discriminative/ so lm_eval can find them.
    force : bool
        If False (default), skip regeneration when both files already exist.
        Pass True to always regenerate from the current dataset.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    topic_path   = out / "topic.json"
    pattern_path = out / "pattern.json"

    if not force and topic_path.exists() and pattern_path.exists():
        print(f"  ✓ Eval data already exists in {out}  (pass --rebuild-eval-data to regenerate)")
        return

    print(f"  Building discriminative eval data from {dataset_path} …")

    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()                  # strip BOM / whitespace
    df["phrase"] = df["phrase"].str.strip()

    topic_records   = []
    pattern_records = []

    for _, row in df.iterrows():
        phrase = row["phrase"]

        # ── topic: single label ───────────────────────────────────────────────
        theme_id = int(row["Semantic_Theme"])
        topic_records.append({
            "input":          phrase,
            "correct_choice": str(theme_id),
        })

        # ── pattern: multi-label, sorted ascending, comma-separated ──────────
        active_ids = sorted(
            trait_id
            for col, trait_id in _TAXONOMY_COLS.items()
            if row.get(col, 0.0) == 1.0
        )
        # Every row must have at least one trait; guard against empty just in case
        correct_choice = ",".join(str(i) for i in active_ids) if active_ids else ""
        pattern_records.append({
            "input":          phrase,
            "correct_choice": correct_choice,
        })

    _write_json(topic_path,   {"test": topic_records})
    _write_json(pattern_path, {"test": pattern_records})

    print(f"  ✓ topic.json   → {topic_path}   ({len(topic_records)} entries)")
    print(f"  ✓ pattern.json → {pattern_path}  ({len(pattern_records)} entries)")


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)