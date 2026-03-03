"""
Shared constants and default paths for the VIVID framework.
"""

import os

# ── Root paths ────────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DATASET      = os.path.join(_ROOT, "dataset", "VIVID_Dataset.csv")
DEFAULT_RESULTS_DIR  = os.path.join(_ROOT, "results")
DISCRIMINATIVE_DIR   = os.path.join(_ROOT, "evaluation", "discriminative")

# ── Model lists ───────────────────────────────────────────────────────────────
OPEN_SOURCE_MODELS = [
    "meta-llama/Llama-4-Scout-17B-16E",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "Qwen/Qwen3-14B",
    "aisingapore/Llama-SEA-LION-v3-8B-IT",
    "Viet-Mistral/Vistral-7B-Chat",
    "GreenNode/GreenMind-Medium-14B-R1",
    "vilm/vinallama-7b-chat",
]

API_MODELS = [
    "gpt-4o",
    "gpt-4.1",
    "gemini-2.5-flash",
]

# Gemini uses OpenAI-compatible endpoint via Google AI Studio
GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai"
)
