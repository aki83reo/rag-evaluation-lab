# config/settings.py
# Experiment knobs. Values come from .env so main.py has no magic numbers.

import os

from utils import load_env

load_env()

# How many chunks retrieval returns to the caller.
TOP_K = int(os.getenv("TOP_K", "4"))

# Report Precision/Recall at these cutoffs.
EVAL_KS = (1, 2, 3, 4)

# Hybrid RRF: fuse this many candidates from each retriever, then keep TOP_K.
RRF_K = int(os.getenv("RRF_K", "60"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "8"))

# V1: "fixed"   V2: "section"
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "section")

# Used only by the V1 fixed-size chunker.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Model names stay in .env; settings just exposes them.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", "") or LLM_MODEL
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "256"))
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

GOLDEN_DATASET_PATH = os.getenv(
    "GOLDEN_DATASET_PATH",
    "data/golden/golden_dataset.json",
)
