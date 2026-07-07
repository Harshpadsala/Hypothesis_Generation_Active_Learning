"""
BATS Pairwise Analogy Evaluation
==================================
For each BATS file (e.g. male-female), builds an N x N rank matrix per layer.

For pair (male, female) and reference pair (ref_male, ref_female):
    predicted_male = ref_male - ref_female + female
    rank = position of true 'male' keyword in cosine similarity search
           against all keyword embeddings in that BATS file

Self-pairs are included (diagonal = comparing pair against itself,
which should always rank 1 since predicted_male collapses back to male).

Usage:
    python evaluate_bats_pairs.py

Input:
    BATS_PATH/<category>/<file>.txt        - raw BATS word pairs
    context_trees/<file_name>/<keyword>/final_embedding.json  - keyword embeddings

Output structure:
    Evaluation_BATS/
        3_Encyclopedic_semantics/
            male - female/
                lookup_table.csv          - pair_id, male, female
                eval_first_crosstab.csv   - N x N matrix, named rows/cols
                eval_first_flat.csv       - flat pair_id_i, pair_id_j, rank
                ... (6 layers x 2 formats = 12 files)
"""

import os
import csv
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ───────────────────────────────────────────────────────────────────
BATS_PATH = "BATS_3.0"                      # root folder containing the 4 BATS categories
CONTEXT_TREES_DIR = "context_trees"         # folder with keyword embeddings
OUTPUT_DIR = "Evaluation_BATS_demo"              # where results will be saved
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def normalize(vec):
    """L2-normalize a vector. Returns the same vector if it has zero norm."""
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def load_pairs(txt_path):
    """
    Load word pairs from a BATS txt file.
    Only the first female/right-side variant is used (e.g. dad-mom, mum is ignored).

    Returns:
        list of (male, female) tuples
    """
    pairs = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            male = parts[0].strip().lower()
            female = parts[1].split("/")[0].strip().lower()  # only first variant
            pairs.append((male, female))
    return pairs


def load_keyword_embeddings(file_name, layer):
    """
    Load and L2-normalize embeddings for every keyword in a BATS file, for one layer.
    Reads from final_embedding.json inside each keyword's folder in context_trees/.

    Args:
        file_name (str): the BATS file folder name (e.g. "male - female")
        layer (str): which layer to load (e.g. "first")

    Returns:
        dict: { keyword: normalized_vector }
    """
    embeddings = {}
    file_path = os.path.join(CONTEXT_TREES_DIR, file_name)

    if not os.path.isdir(file_path):
        return embeddings

    for keyword in os.listdir(file_path):
        keyword_path = os.path.join(file_path, keyword)
        final_emb_file = os.path.join(keyword_path, "final_embedding.json")

        if not os.path.exists(final_emb_file):
            continue

        with open(final_emb_file, "r") as f:
            data = json.load(f)

        # data looks like { keyword: { "first": [...], "last": [...], ... } }
        if keyword in data and layer in data[keyword]:
            vec = np.array(data[keyword][layer])
            embeddings[keyword] = normalize(vec)

    return embeddings


def cosine_rank(predicted_vec, embeddings, true_keyword):
    """
    Rank all keywords by cosine similarity to predicted_vec and return
    the 1-based rank of true_keyword.

    Args:
        predicted_vec (np.array): the analogy-predicted vector (already normalized or raw)
        embeddings (dict): { keyword: normalized_vector }
        true_keyword (str): the keyword we expect to find at the top

    Returns:
        int or None: 1-based rank, or None if true_keyword not in embeddings
    """
    keywords = list(embeddings.keys())
    matrix = np.array(list(embeddings.values()))

    pred_norm = normalize(predicted_vec)
    sims = cosine_similarity([pred_norm], matrix)[0]

    ranked_keywords = [keywords[i] for i in np.argsort(sims)[::-1]]

    if true_keyword not in ranked_keywords:
        return None

    return ranked_keywords.index(true_keyword) + 1


def evaluate_file(txt_path, file_name, out_dir):
    """
    Run the full N x N evaluation for one BATS file, across all 6 layers.
    Saves lookup_table.csv once, plus crosstab + flat CSVs per layer.
    """
    pairs = load_pairs(txt_path)
    n = len(pairs)
    if n == 0:
        print(f"  [SKIP] {file_name} - no pairs found")
        return

    os.makedirs(out_dir, exist_ok=True)

    # ── Save lookup table (pair_id -> male, female) ──────────────────────────
    lookup_path = os.path.join(out_dir, "lookup_table.csv")
    with open(lookup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "male", "female"])
        for pair_id, (male, female) in enumerate(pairs):
            writer.writerow([pair_id, male, female])

    # ── Run evaluation per layer ──────────────────────────────────────────────
    for layer in LAYER_NAMES:
        embeddings = load_keyword_embeddings(file_name, layer)

        if len(embeddings) == 0:
            print(f"  [SKIP] {file_name} / {layer} - no embeddings found")
            continue

        # rank_matrix[i][j] = rank of pair i's male when using pair j as analogy reference
        rank_matrix = [[None] * n for _ in range(n)]

        for i, (male, female) in enumerate(pairs):
            if male not in embeddings or female not in embeddings:
                continue  # can't evaluate this pair, leave row as None

            for j, (ref_male, ref_female) in enumerate(pairs):
                if ref_male not in embeddings or ref_female not in embeddings:
                    continue

                # analogy: predicted_male = ref_male - ref_female + female
                # when i == j (self-pair), this collapses to: male - female + female = male
                predicted = embeddings[ref_male] - embeddings[ref_female] + embeddings[female]

                rank = cosine_rank(predicted, embeddings, male)
                rank_matrix[i][j] = rank

        # ── Save crosstab CSV (named rows/cols) ──────────────────────────────
        pair_labels = [f"{m}-{f}" for m, f in pairs]
        crosstab_path = os.path.join(out_dir, f"eval_{layer}_crosstab.csv")
        with open(crosstab_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([""] + pair_labels)  # header row
            for i, row_label in enumerate(pair_labels):
                writer.writerow([row_label] + [rank_matrix[i][j] for j in range(n)])

        # ── Save flat CSV (pair_id_i, pair_id_j, rank) ───────────────────────
        flat_path = os.path.join(out_dir, f"eval_{layer}_flat.csv")
        with open(flat_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pair_id_i", "pair_id_j", "rank"])
            for i in range(n):
                for j in range(n):
                    writer.writerow([i, j, rank_matrix[i][j]])

        print(f"  [SAVED] {file_name} / {layer} - crosstab + flat CSVs")


def is_already_done(out_dir):
    """Check if all expected output files already exist for this BATS file."""
    if not os.path.isdir(out_dir):
        return False
    expected_files = ["lookup_table.csv"]
    for layer in LAYER_NAMES:
        expected_files.append(f"eval_{layer}_crosstab.csv")
        expected_files.append(f"eval_{layer}_flat.csv")
    return all(os.path.exists(os.path.join(out_dir, f)) for f in expected_files)


if __name__ == "__main__":
    for category in sorted(os.listdir(BATS_PATH)):              # e.g. 3_Encyclopedic_semantics
        category_path = os.path.join(BATS_PATH, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")

        for txt_file in sorted(os.listdir(category_path)):       # e.g. "E10 [male - female].txt"
            if not txt_file.endswith(".txt"):
                continue

            txt_path = os.path.join(category_path, txt_file)

            # Extract clean file_name from "E10 [male - female].txt" -> "male - female"
            file_name = txt_file.split("[")[1].split("]")[0]

            out_dir = os.path.join(OUTPUT_DIR, category, file_name)

            # Skip if already fully processed
            if is_already_done(out_dir):
                print(f" [SKIP] {file_name} - already complete")
                continue

            print(f" Processing: {file_name}")
            evaluate_file(txt_path, file_name, out_dir)

    print("\nAll done!")