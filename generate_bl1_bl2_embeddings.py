"""
generate_bl1_bl2_embeddings.py

Baseline embeddings for every root keyword, saved beside its tree so the
three embeddings of a root are in one folder:

Baseline 1: SapBERT embedding of each root keyword on its own, with no
definition, no context and no tree (computed here).

Baseline 2: the root keyword in its own definition, with no tree. Already
computed by generate_embeddings.py pass 1 (word_bank/<root>/raw_enc_sapbert.json);
copied here, not recomputed. Run generate_embeddings.py first.

The method is the one in Hypothesis_Generation_Active_Learning
(compute_baseline1_embeddings.py), with SapBERT in place of
bert-base-uncased:
    - the keyword text goes through SapBERT once, no special tokens (no
      [CLS] or [SEP]), all hidden states;
    - the six layer strategies of generate_embeddings.py (LAYERS);
    - mean of all the keyword's tokens, per layer.

The text embedded is the keyword's search phrase
(build_context_tree.search_forms_for), the same form that is given to the
model for its definition and matched in the definition for baseline 2 and
the tree embeddings: "_" becomes a space (acetic_acid -> "acetic acid"),
and a keyword wrapped in brackets loses them ((ABCD1) -> "ABCD1").

Roots: every root keyword of diseases.txt and prep_drugs.txt that has a
context tree, so the three embeddings are compared on the same roots.
Roots without a tree (removed_rootkeyword/roots_without_definition_or_tree.csv)
are skipped.

The three embeddings of a root, all in context_trees/<root>/:
    baseline1_embedding_sapbert.json   baseline 1 (this script)
    baseline2_embedding_sapbert.json   baseline 2 (this script, copied from the word bank)
    final_embedding_sapbert.json       tree (generate_embeddings.py pass 2)

Output, both baselines in the same shape:
    {"keyword", "model", "text", "n_tokens", "embedding": {layer: [768 floats]}}
    baseline 1: text is the search phrase embedded alone.
    baseline 2: text is the keyword's first match in its definition; n_tokens
    is null; plus "source", the word bank file it was copied from.

Log: logs/bl1_bl2_embedding_log.csv, one row per root keyword.

Run directly (GPU, research311 environment), after generate_embeddings.py:

    python generate_bl1_bl2_embeddings.py

Author: Harsh Padsala
Date: 2026-11-14
"""

import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from build_context_tree import CONTEXT_TREES_DIR, WORD_BANK_DIR, search_forms_for
from generate_embeddings import LAYERS, MODEL_NAME, MODEL_TAG, layer_embeddings, log

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

ROOT_FILES = ["diseases.txt", "prep_drugs.txt"]
BASELINE1_FILE = f"baseline1_embedding_{MODEL_TAG}.json"
BASELINE2_FILE = f"baseline2_embedding_{MODEL_TAG}.json"
RAW_FILE = f"raw_enc_{MODEL_TAG}.json"  # generate_embeddings.py pass 1 output in the word bank
BASELINE_LOG_PATH = os.path.join("logs", "bl1_bl2_embedding_log.csv")


def baseline1_embedding(keyword, model, tokenizer, device):
    """Mean of all the tokens of the keyword's search phrase, per layer.

    Returns
    -------
    dict
        keyword, model, text, n_tokens, embedding ({layer: vector}).
    """
    _, text = search_forms_for(keyword)
    offsets, layers = layer_embeddings(text, model, tokenizer, device)
    return {"keyword": keyword, "model": MODEL_NAME, "text": text, "n_tokens": len(offsets),
            "embedding": {name: layers[name].mean(axis=0).tolist() for name in LAYERS}}


def baseline2_embedding(keyword):
    """The keyword's pass 1 entry from the word bank, in baseline 1's shape.
    None if it has no file or no vector."""
    source = os.path.join(WORD_BANK_DIR, keyword, RAW_FILE)
    if not os.path.exists(source):
        return None
    with open(source) as f:
        raw = json.load(f)
    if not raw.get("raw_enc"):
        return None
    return {"keyword": keyword, "model": raw["model"], "text": raw["match"], "n_tokens": None,
            "source": source, "embedding": raw["raw_enc"]}


def main():
    run_start = time.time()
    rows = []
    for root_file in ROOT_FILES:
        with open(root_file) as f:
            roots = list(dict.fromkeys(line.strip() for line in f if line.strip()))
        rows += [{"root_keyword": root, "root_file": root_file} for root in roots]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}; {len(rows):,} root keywords")
    try:
        for row in rows:
            tree_dir = os.path.join(CONTEXT_TREES_DIR, row["root_keyword"])
            if not os.path.exists(os.path.join(tree_dir, "tree.json")):
                row.update(text=None, n_tokens=None, bl1_saved=False, bl2_saved=False, note="no context tree")
                continue
            entry = baseline1_embedding(row["root_keyword"], model, tokenizer, device)
            with open(os.path.join(tree_dir, BASELINE1_FILE), "w") as f:
                json.dump(entry, f)
            bl2 = baseline2_embedding(row["root_keyword"])
            if bl2 is not None:
                with open(os.path.join(tree_dir, BASELINE2_FILE), "w") as f:
                    json.dump(bl2, f)
            row.update(text=entry["text"], n_tokens=entry["n_tokens"], bl1_saved=True, bl2_saved=bl2 is not None,
                       note="" if bl2 is not None else f"no baseline 2 vector in {RAW_FILE}")
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    baseline_log = pd.DataFrame(rows, columns=["root_keyword", "root_file", "text", "n_tokens",
                                               "bl1_saved", "bl2_saved", "note"])
    baseline_log.to_csv(BASELINE_LOG_PATH, index=False)
    log(f"{len(baseline_log):,} root keywords: baseline 1 saved {baseline_log['bl1_saved'].sum():,}, "
        f"baseline 2 copied {baseline_log['bl2_saved'].sum():,}, "
        f"{(baseline_log['note'] == 'no context tree').sum()} without a context tree skipped; "
        f"log: {BASELINE_LOG_PATH}; total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
