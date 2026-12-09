"""
generate_level2_embeddings.py

A tree embedding from the first two levels only: the root (depth 1) and
its children (depth 2); the depth 3 nodes are left out. Tests whether the
deepest level is what makes the tree embedding worse than baselines 1
and 2 (in the full tree the root is only about 9% of the weight, depth 3
nodes most of the rest).

Same method as generate_embeddings.py pass 2, on the tree cut after depth
2: each node's raw vector (word_bank/<k>/raw_enc_sapbert.json, from pass
1) with weight 1 / (depth + 1), final = sum(weight * vector) / sum(weight),
per layer strategy; a node without a vector is left out and counted. No
model and no GPU: only the existing raw vectors are read, so run
generate_embeddings.py first.

Saved beside the full tree embedding:
    context_trees/<root>/final_embedding_level2_sapbert.json
        {"keyword", "model", "levels", "n_nodes", "nodes_without_vectors", "final_embedding": {layer: [768 floats]}}
A tree whose root has no vector gets no file (as pass 2).

Log: logs/final_embedding_level2_log.csv, one row per tree.

Run directly (research311 environment):

    python generate_level2_embeddings.py

Author: Harsh Padsala
Date: 2026-11-22
"""

import json
import os
import time

import pandas as pd

from build_context_tree import CONTEXT_TREES_DIR, WORD_BANK_DIR
from generate_embeddings import MODEL_TAG, RAW_FILE, final_embedding, log

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MAX_DEPTH = 2  # root is depth 1
LEVEL_FILE = f"final_embedding_level{MAX_DEPTH}_{MODEL_TAG}.json"
LEVEL_LOG_PATH = os.path.join("logs", f"final_embedding_level{MAX_DEPTH}_log.csv")


def cut_tree(node, max_depth=MAX_DEPTH):
    """Copy of `node` without nodes deeper than `max_depth`."""
    children = [cut_tree(c, max_depth) for c in node.get("children", []) if c["depth"] <= max_depth]
    return {**node, "children": children}


def load_raw_encs():
    """{keyword: raw_enc} from every word_bank/<k>/raw_enc_sapbert.json."""
    raw_encs = {}
    for keyword in os.listdir(WORD_BANK_DIR):
        path = os.path.join(WORD_BANK_DIR, keyword, RAW_FILE)
        if os.path.exists(path):
            with open(path) as f:
                raw_encs[keyword] = json.load(f)["raw_enc"]
    return raw_encs


def main():
    start = time.time()
    raw_encs = load_raw_encs()
    log(f"{len(raw_encs):,} raw vectors read ({time.time() - start:.0f}s)")

    rows = []
    for root in sorted(os.listdir(CONTEXT_TREES_DIR)):
        tree_path = os.path.join(CONTEXT_TREES_DIR, root, "tree.json")
        if not os.path.exists(tree_path):
            continue
        with open(tree_path) as f:
            tree = cut_tree(json.load(f))
        result = {**final_embedding(tree, raw_encs), "levels": MAX_DEPTH}
        out_path = os.path.join(CONTEXT_TREES_DIR, root, LEVEL_FILE)
        saved = bool(raw_encs.get(tree["keyword"])) and bool(result["final_embedding"])
        if saved:
            with open(out_path, "w") as f:
                json.dump(result, f)
        elif os.path.exists(out_path):
            os.remove(out_path)  # an older file would no longer match the tree
        rows.append({"root": root, "n_nodes": result["n_nodes"], "nodes_without_vectors": result["nodes_without_vectors"],
                     "saved": saved, "note": "" if saved else "root keyword has no vector"})

    level_log = pd.DataFrame(rows, columns=["root", "n_nodes", "nodes_without_vectors", "saved", "note"])
    level_log.to_csv(LEVEL_LOG_PATH, index=False)
    log(f"{level_log['saved'].sum():,} of {len(level_log):,} trees have a level {MAX_DEPTH} embedding "
        f"(median {level_log['n_nodes'].median():.0f} nodes); log: {LEVEL_LOG_PATH}; total {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
