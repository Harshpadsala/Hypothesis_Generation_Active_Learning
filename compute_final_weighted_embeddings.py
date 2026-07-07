"""
Compute Final Weighted Embeddings
==================================
Reads the 6 embedding files for each keyword from context_trees/ and computes
one final weighted embedding per keyword per layer. Saves all 6 layer results
together in a single final_embedding.json per keyword.

Usage:
    python compute_final_weighted_embeddings.py

Weighting formula:
    Every individual occurrence vector is weighted separately by its node's depth
    using 1/(depth+1). No mean-pooling is done at any stage — every occurrence
    contributes independently to the final sum.

    final = sum_over_all_nodes_and_occurrences( vector * 1/(depth+1) )
            ----------------------------------------------------------
            sum_over_all_nodes_and_occurrences( 1/(depth+1) )

Input structure:
    context_trees/
        animal-shelter/
            aquarium/
                tree.json
                embdng_tree_v2_first.json
                embdng_tree_v2_first_two.json
                ... (6 files total)

Output structure (saved directly inside context_trees, next to existing files):
    context_trees/
        animal-shelter/
            aquarium/
                tree.json
                embdng_tree_v2_first.json
                ... (6 files total)
                final_embedding.json   <- new output file

final_embedding.json content:
    {
      "aquarium": {
        "first": [768-dim vector],
        "first_two": [768-dim vector],
        ... (6 layers total)
      }
    }
"""

import os
import json
import numpy as np

# ── Config ───────────────────────────────────────────────────────────────────
INPUT_DIR = "context_trees"   # folder with all keyword embeddings; output is saved here too

# The 6 layer strategy names and their corresponding file names
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def layer_filename(layer_name):
    """Build the embedding file name for a given layer strategy."""
    return f"embdng_tree_v2_{layer_name}.json"


def compute_weighted_embedding(layer_data):
    """
    Given all nodes of one keyword's tree from one layer file,
    return a single weighted embedding vector for that layer.

    Each node looks like:
        "water||aquarium": {
            "data": [depth, response],
            "raw_enc": [[v1...v768], [v1...v768], ...]   <- one vector per occurrence
        }

    Every individual occurrence vector is weighted separately using 1/(depth+1).
    No mean-pooling — each occurrence contributes independently to the final sum.

    Args:
        layer_data (dict): loaded contents of one embdng_tree_v2_<layer>.json file

    Returns:
        list or None: 768-dim weighted vector as a plain list, or None if no valid vectors found
    """
    weighted_sum = None
    weight_total = 0.0

    for node_key, node in layer_data.items():
        depth = node["data"][0]              # depth is first element of data
        weight = 1.0 / (depth + 1)            # weight depends only on depth, same for all occurrences in this node

        # raw_enc is a list of vectors — one per occurrence of the keyword in its response
        for occurrence_vec in node["raw_enc"]:
            vec = np.array(occurrence_vec)

            if weighted_sum is None:
                weighted_sum = weight * vec
            else:
                weighted_sum += weight * vec

            weight_total += weight

    if weighted_sum is None or weight_total == 0:
        return None  # no valid vectors found for this keyword

    return (weighted_sum / weight_total).tolist()  # normalize and return as plain list for JSON


def process_keyword(keyword_path, keyword):
    """
    Compute weighted embeddings for all 6 layers of one keyword.

    Args:
        keyword_path (str): path to the keyword folder (contains tree.json + 6 embedding files)
        keyword (str): the keyword name (used as the top-level key in output)

    Returns:
        dict: { layer_name: weighted_vector } for layers that were found
    """
    keyword_result = {}  # { layer_name: weighted_vector }

    for layer in LAYER_NAMES:
        layer_file = os.path.join(keyword_path, layer_filename(layer))
        if not os.path.exists(layer_file):
            print(f"  [SKIP] {keyword} / {layer} - file not found")
            continue

        with open(layer_file, "r") as f:
            layer_data = json.load(f)

        weighted_emb = compute_weighted_embedding(layer_data)
        if weighted_emb is not None:
            keyword_result[layer] = weighted_emb
            print(f"  [OK] {keyword} / {layer}")
        else:
            print(f"  [EMPTY] {keyword} / {layer} - no valid vectors")

    return keyword_result


if __name__ == "__main__":

    for file_name in os.listdir(INPUT_DIR):                        # e.g. animal-shelter
        file_path = os.path.join(INPUT_DIR, file_name)
        if not os.path.isdir(file_path):
            continue

        print(f"\nProcessing file: {file_name}")

        for keyword in os.listdir(file_path):                      # e.g. aquarium
            keyword_path = os.path.join(file_path, keyword)
            if not os.path.isdir(keyword_path):
                continue

            keyword_result = process_keyword(keyword_path, keyword)

            # Save final_embedding.json directly inside the keyword's existing folder
            # right next to tree.json and the 6 embedding files — no separate output folder needed
            out_file = os.path.join(keyword_path, "final_embedding.json")
            with open(out_file, "w") as f:
                json.dump({keyword: keyword_result}, f)
            print(f"  [SAVED] {out_file}")

    print("\nDone!")