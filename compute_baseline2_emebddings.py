"""
Compute Baseline 2 Embeddings
================================
Extracts the root node embedding for each keyword from the existing
embdng_tree_v2_<layer>.json files in output_trees/.

The root node key is "keyword||None" — its raw_enc is the keyword embedding
extracted from within its LLM-generated definition sentence by BERT.
This is the keyword in context of its definition (single sentence, no tree).

If multiple occurrence vectors exist in raw_enc, they are mean-pooled.

Layers: all 6 (first, first_two, first_three, last, last_two, last_three)

Output per keyword folder:
    baseline2_embedding.json
    {
        "keyword": {
            "first":       [768-dim vector],
            "first_two":   [768-dim vector],
            "first_three": [768-dim vector],
            "last":        [768-dim vector],
            "last_two":    [768-dim vector],
            "last_three":  [768-dim vector]
        }
    }

Note: no BERT model loaded — reads from already computed embedding files.

Usage:
    python compute_baseline2_embeddings.py

Input:
    output_trees/<domain>/<keyword>/embdng_tree_v2_<layer>.json

Output:
    output_trees/<domain>/<keyword>/baseline2_embedding.json
"""

import os
import json
import numpy as np
from datetime import datetime

# -- Config -------------------------------------------------------------------
OUTPUT_TREES_DIR = "output_trees"
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


if __name__ == "__main__":

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    processed = 0
    skipped = 0
    errors = []

    for domain in sorted(os.listdir(OUTPUT_TREES_DIR)):
        domain_path = os.path.join(OUTPUT_TREES_DIR, domain)
        if not os.path.isdir(domain_path):
            continue

        print(f"Domain: {domain}")

        for keyword in sorted(os.listdir(domain_path)):
            keyword_path = os.path.join(domain_path, keyword)
            if not os.path.isdir(keyword_path):
                continue

            out_file = os.path.join(keyword_path, "baseline2_embedding.json")
            root_key = f"{keyword}||None"
            layer_embeddings = {}

            try:
                for layer in LAYER_NAMES:
                    emb_file = os.path.join(keyword_path, f"embdng_tree_v2_{layer}.json")

                    if not os.path.exists(emb_file):
                        print(f"  [SKIP] {keyword}/{layer} - embedding file not found")
                        continue

                    with open(emb_file, "r") as f:
                        data = json.load(f)

                    if root_key not in data:
                        print(f"  [SKIP] {keyword}/{layer} - root node not found")
                        continue

                    raw_enc = data[root_key]["raw_enc"]  # list of occurrence vectors

                    if len(raw_enc) == 0:
                        print(f"  [SKIP] {keyword}/{layer} - empty raw_enc")
                        continue

                    # mean-pool across occurrences (usually just 1)
                    vec = np.mean(np.array(raw_enc), axis=0).tolist()
                    layer_embeddings[layer] = vec

                if len(layer_embeddings) == 0:
                    print(f"  [SKIP] {keyword} - no layers extracted")
                    skipped += 1
                    continue

                with open(out_file, "w") as f:
                    json.dump({keyword: layer_embeddings}, f)

                print(f"  [OK] {keyword}")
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