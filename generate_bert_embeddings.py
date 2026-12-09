"""
generate_bert_embeddings.py

Baseline 1, baseline 2 and the final tree embedding with bert-base-uncased
(the model of Hypothesis_Generation_Active_Learning) in place of SapBERT,
to compare the two models on the same definitions and trees. Same method
and same code as the SapBERT run; only the model changes, and every file
name ends in _bert instead of _sapbert, so the SapBERT files are not
touched.

    Pass 1, raw vectors: generate_embeddings.py pass 1 (every word bank
        definition, no special tokens, six layer strategies, mean of the
        tokens of the keyword's first match in its definition).
        word_bank/<keyword>/raw_enc_bert.json
    Pass 2, final embedding: generate_embeddings.py pass 2 (depth-weighted
        mean, weight 1 / (depth + 1)).
        context_trees/<root>/final_embedding_bert.json
    Baseline 1: generate_bl1_bl2_embeddings.py (the root's search phrase
        alone, mean of its tokens).
        context_trees/<root>/baseline1_embedding_bert.json
    Baseline 2: the root's pass 1 vector, copied.
        context_trees/<root>/baseline2_embedding_bert.json

The output files have the same shape as the SapBERT ones; "model" is
bert-base-uncased. bert-base-uncased lowercases its input; the keyword is
still found by character offsets in the original text, so the matching is
the same as for SapBERT.

Logs (new names, the SapBERT logs are not touched):
    logs/embedding_log_bert.csv
    logs/final_embedding_log_bert.csv
    logs/bl1_bl2_embedding_log_bert.csv

Run directly (GPU, research311 environment):

    python generate_bert_embeddings.py

Author: Harsh Padsala
Date: 2026-11-24
"""

import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import generate_bl1_bl2_embeddings as bl
import generate_embeddings as ge
from build_context_tree import CONTEXT_TREES_DIR

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_NAME = "bert-base-uncased"
MODEL_TAG = "bert"  # used in the file names

# The SapBERT scripts read these module constants; point them at BERT and _bert files.
ge.MODEL_NAME = bl.MODEL_NAME = MODEL_NAME
ge.MODEL_TAG = bl.MODEL_TAG = MODEL_TAG
ge.RAW_FILE = bl.RAW_FILE = f"raw_enc_{MODEL_TAG}.json"
ge.FINAL_FILE = f"final_embedding_{MODEL_TAG}.json"
ge.EMBEDDING_LOG_PATH = os.path.join("logs", f"embedding_log_{MODEL_TAG}.csv")
ge.FINAL_EMBEDDING_LOG_PATH = os.path.join("logs", f"final_embedding_log_{MODEL_TAG}.csv")
bl.BASELINE1_FILE = f"baseline1_embedding_{MODEL_TAG}.json"
bl.BASELINE2_FILE = f"baseline2_embedding_{MODEL_TAG}.json"
bl.BASELINE_LOG_PATH = os.path.join("logs", f"bl1_bl2_embedding_log_{MODEL_TAG}.csv")

log = ge.log


def embed_baselines(model, tokenizer, device):
    """Baseline 1 and 2 for every root keyword with a tree (generate_bl1_bl2_embeddings.main without the model load)."""
    rows = []
    for root_file in bl.ROOT_FILES:
        with open(root_file) as f:
            roots = list(dict.fromkeys(line.strip() for line in f if line.strip()))
        rows += [{"root_keyword": root, "root_file": root_file} for root in roots]

    for row in rows:
        tree_dir = os.path.join(CONTEXT_TREES_DIR, row["root_keyword"])
        if not os.path.exists(os.path.join(tree_dir, "tree.json")):
            row.update(text=None, n_tokens=None, bl1_saved=False, bl2_saved=False, note="no context tree")
            continue
        entry = bl.baseline1_embedding(row["root_keyword"], model, tokenizer, device)
        with open(os.path.join(tree_dir, bl.BASELINE1_FILE), "w") as f:
            json.dump(entry, f)
        bl2 = bl.baseline2_embedding(row["root_keyword"])
        if bl2 is not None:
            with open(os.path.join(tree_dir, bl.BASELINE2_FILE), "w") as f:
                json.dump(bl2, f)
        row.update(text=entry["text"], n_tokens=entry["n_tokens"], bl1_saved=True, bl2_saved=bl2 is not None,
                   note="" if bl2 is not None else f"no baseline 2 vector in {bl.RAW_FILE}")

    baseline_log = pd.DataFrame(rows, columns=["root_keyword", "root_file", "text", "n_tokens",
                                               "bl1_saved", "bl2_saved", "note"])
    baseline_log.to_csv(bl.BASELINE_LOG_PATH, index=False)
    log(f"baselines: {len(baseline_log):,} root keywords, baseline 1 saved {baseline_log['bl1_saved'].sum():,}, "
        f"baseline 2 saved {baseline_log['bl2_saved'].sum():,}, "
        f"{(baseline_log['note'] == 'no context tree').sum()} without a context tree skipped; log: {bl.BASELINE_LOG_PATH}")


def main():
    run_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}")
    try:
        raw_encs = ge.embed_word_bank(model, tokenizer, device)  # pass 1, needed by baseline 2 and the trees
        embed_baselines(model, tokenizer, device)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    ge.embed_trees(raw_encs)  # pass 2
    log(f"done, total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
