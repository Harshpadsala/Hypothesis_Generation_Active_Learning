"""
Recompute Embeddings from Existing Trees
==========================================
Standalone script that regenerates BERT embeddings and final weighted embeddings
for all keywords in output_trees/ that already have tree.json.

Skips tree building entirely — trees are assumed to already exist.
Overwrites any existing embdng_tree_v2_*.json and final_embedding.json files.

Steps per keyword:
    1. Load tree.json
    2. Generate fresh embdng_tree_v2_*.json (all 6 layers) using fixed embed_texts
    3. Compute fresh final_embedding.json (depth-weighted)

Usage:
    python recompute_embeddings.py

Input:
    output_trees/<domain>/<keyword>/tree.json

Output (overwrites existing):
    output_trees/<domain>/<keyword>/embdng_tree_v2_<layer>.json  (6 files)
    output_trees/<domain>/<keyword>/final_embedding.json
"""

import os
import json
import time
import numpy as np
import torch
from datetime import datetime

import hierarchical_emb_tree_builder as heb

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_TREES_DIR = "output_trees"
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def compute_final_embeddings(PATH_keyword_folder, keyword):
    """Compute depth-weighted final embeddings from the 6 layer embedding files.
    Saves final_embedding.json next to tree.json in the keyword folder.

    Weighting formula:
        weight = 1 / (depth + 1) per node
        Each occurrence vector within a node is weighted independently.
        final = sum(weight * occurrence_vector) / sum(weight)

    Args:
        PATH_keyword_folder (str): path to keyword folder
        keyword (str): the keyword name
    """
    keyword_result = {}

    for layer in LAYER_NAMES:
        layer_file = os.path.join(PATH_keyword_folder, f"embdng_tree_v2_{layer}.json")
        if not os.path.exists(layer_file):
            print(f"    [SKIP] {keyword} / {layer} - embedding file not found")
            continue

        with open(layer_file, "r") as f:
            layer_data = json.load(f)

        weighted_sum = None
        weight_total = 0.0

        for node_key, node in layer_data.items():
            depth = node["data"][0]
            weight = 1.0 / (depth + 1)

            for occurrence_vec in node["raw_enc"]:
                vec = np.array(occurrence_vec)
                weighted_sum = weight * vec if weighted_sum is None else weighted_sum + weight * vec
                weight_total += weight

        if weighted_sum is not None and weight_total > 0:
            keyword_result[layer] = (weighted_sum / weight_total).tolist()
        else:
            print(f"    [EMPTY] {keyword} / {layer} - no valid vectors found")

    out_file = os.path.join(PATH_keyword_folder, "final_embedding.json")
    with open(out_file, "w") as f:
        json.dump({keyword: keyword_result}, f)
    print(f"    [SAVED] final_embedding.json")


if __name__ == "__main__":

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Load BERT once — reused for all keywords
    print("Loading BERT model...")
    OBJ_emb = heb.HierarchEmbdTree()
    print("Model loaded.\n")

    processed = 0
    skipped = 0
    errors = []

    for domain in sorted(os.listdir(OUTPUT_TREES_DIR)):
        domain_path = os.path.join(OUTPUT_TREES_DIR, domain)
        if not os.path.isdir(domain_path):
            continue

        print(f"\nDomain: {domain}")

        for keyword in sorted(os.listdir(domain_path)):
            keyword_path = os.path.join(domain_path, keyword)
            if not os.path.isdir(keyword_path):
                continue

            tree_file = os.path.join(keyword_path, "tree.json")
            if not os.path.exists(tree_file):
                print(f"  [SKIP] {keyword} - tree.json not found")
                skipped += 1
                continue

            print(f"  Processing: {keyword}")

            try:
                t_start = time.time()

                # Step 1: Generate fresh embdng_tree_v2_*.json for all 6 layers
                OBJ_emb.create_embeddings(
                    PATH_ContextForst=domain_path,
                    layer_strategy='all',
                    topic=keyword,
                    keyword_filter=keyword  # only process this keyword
                )

                torch.cuda.empty_cache()

                # Step 2: Compute fresh final_embedding.json
                compute_final_embeddings(keyword_path, keyword)

                elapsed = time.time() - t_start
                print(f"    Done in {elapsed:.1f}s")
                processed += 1

            except Exception as e:
                print(f"  [ERROR] {keyword} - {e}")
                errors.append((keyword, str(e)))

    print(f"\nDone. Processed: {processed} | Skipped: {skipped} | Errors: {len(errors)}")
    if errors:
        print("Errors:")
        for keyword, err in errors:
            print(f"  {keyword}: {err}")

    end_time = datetime.now()
    print(f"\nEnd time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {str(end_time - start_time).split('.')[0]}")