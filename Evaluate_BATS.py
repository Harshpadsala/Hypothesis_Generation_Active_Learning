"""
BATS Pairwise Analogy Evaluation
==================================
For each BATS file, builds an N x N rank matrix per layer.

For pair (word1, word2) and reference pair (ref_word1, ref_word2):
    predicted_word1 = ref_word1 - ref_word2 + word2
    rank = position of true word1 in cosine similarity search
           against global corpus (all keywords across all BATS files)

Self-pairs are included (diagonal = comparing pair against itself,
which should always rank 1 since predicted_word1 collapses back to word1).

Usage:
    python Evaluate_BATS.py

Input:
    BATS_PATH/<category>/<file>.txt        - raw BATS word pairs
    context_trees/<file_name>/<keyword>/final_embedding.json  - keyword embeddings

Output structure:
    Evaluation_BATS/
        3_Encyclopedic_semantics/
            male - female/
                lookup_table.csv            - pair_id, word1, word2 (all pairs)
                filtered_lookup_table.csv   - pair_id, word1, word2 (filtered pairs only)
                eval_first_crosstab.csv     - N x N matrix, named rows/cols
                eval_first_flat.csv         - flat pair_id_i, pair_id_j, rank
                ... (6 layers x 2 formats = 12 files)
"""

import os
import csv
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ───────────────────────────────────────────────────────────────────
BATS_PATH = "BATS_3.0"              # root folder containing the 4 BATS categories
CONTEXT_TREES_DIR = "context_trees" # folder with keyword embeddings
OUTPUT_DIR = "Evaluation_BATS"      # where results will be saved
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def normalize(vec):
    """L2-normalize a vector. Returns the same vector if it has zero norm."""
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def load_pairs(txt_path):
    """
    Load word pairs from a BATS txt file.
    Only the first right-side variant is used (e.g. dad-mom, mum is ignored).

    Returns:
        list of (word1, word2) tuples — word1 is left side, word2 is right side
    """
    pairs = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            word1 = parts[0].strip().lower()
            word2 = parts[1].split("/")[0].strip().lower()  # only first variant
            pairs.append((word1, word2))
    return pairs


def load_keyword_embeddings(file_name, layer):
    """
    Load and L2-normalize embeddings for every keyword in a BATS file, for one layer.
    Reads from final_embedding.json inside each keyword's folder in context_trees/.
    Used only to check if pair keywords exist — not for similarity search.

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

        if keyword in data and layer in data[keyword]:
            vec = np.array(data[keyword][layer])
            embeddings[keyword] = normalize(vec)

    return embeddings


def load_all_embeddings(layer):
    """
    Load and L2-normalize embeddings for ALL keywords across ALL folders in context_trees/.
    Builds the global corpus used for similarity search.

    Args:
        layer (str): which layer to load (e.g. "first")

    Returns:
        dict: { keyword: normalized_vector } for every keyword that has a final_embedding.json
    """
    embeddings = {}

    for file_name in os.listdir(CONTEXT_TREES_DIR):
        file_path = os.path.join(CONTEXT_TREES_DIR, file_name)
        if not os.path.isdir(file_path):
            continue

        for keyword in os.listdir(file_path):
            keyword_path = os.path.join(file_path, keyword)
            final_emb_file = os.path.join(keyword_path, "final_embedding.json")

            if not os.path.exists(final_emb_file):
                continue

            with open(final_emb_file, "r") as f:
                data = json.load(f)

            if keyword in data and layer in data[keyword]:
                vec = np.array(data[keyword][layer])
                embeddings[keyword] = normalize(vec)

    return embeddings


def cosine_rank(predicted_vec, corpus, true_keyword):
    """
    Rank all keywords in corpus by cosine similarity to predicted_vec.
    Returns the 1-based rank of true_keyword.

    Args:
        predicted_vec (np.array): the analogy-predicted vector
        corpus (dict): { keyword: normalized_vector } — global search space
        true_keyword (str): the keyword we expect to find at the top

    Returns:
        int or None: 1-based rank, or None if true_keyword not in corpus
    """
    keywords = list(corpus.keys())
    matrix = np.array(list(corpus.values()))

    pred_norm = normalize(predicted_vec)
    sims = cosine_similarity([pred_norm], matrix)[0]

    ranked_keywords = [keywords[i] for i in np.argsort(sims)[::-1]]

    if true_keyword not in ranked_keywords:
        return None

    return ranked_keywords.index(true_keyword) + 1


def evaluate_file(txt_path, file_name, out_dir, global_embeddings):
    """
    Run the full N x N evaluation for one BATS file, across all 6 layers.

    Pairs are loaded from the BATS file (first variant only).
    Filtered pairs exclude any pair where word2 also appears as word1 in the same file.
    Similarity search is done against global_embeddings — all keywords across all BATS files.

    Saves:
        lookup_table.csv          - all original pairs
        filtered_lookup_table.csv - pairs after removing contaminated ones
        eval_<layer>_crosstab.csv - N x N rank matrix with named rows/cols
        eval_<layer>_flat.csv     - flat pair_id_i, pair_id_j, rank
    """
    pairs = load_pairs(txt_path)
    if len(pairs) == 0:
        print(f"  [SKIP] {file_name} - no pairs found")
        return

    os.makedirs(out_dir, exist_ok=True)

    # ── Save original lookup table (all pairs) ────────────────────────────────
    lookup_path = os.path.join(out_dir, "lookup_table.csv")
    with open(lookup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "word1", "word2"])
        for pair_id, (word1, word2) in enumerate(pairs):
            writer.writerow([pair_id, word1, word2])

    # ── Filter pairs — remove any pair where word1 appears as word2 elsewhere ─
    # e.g. if "ice-water" and "icicle-ice" both exist, remove "ice-water"
    # because "ice" appears as word2 in "icicle-ice"
    all_word2s = {word2 for word1, word2 in pairs}
    filtered_pairs = [(word1, word2) for word1, word2 in pairs if word1 not in all_word2s]

    # Save filtered lookup table with sequential IDs
    filtered_lookup_path = os.path.join(out_dir, "filtered_lookup_table.csv")
    with open(filtered_lookup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "word1", "word2"])
        for pair_id, (word1, word2) in enumerate(filtered_pairs):
            writer.writerow([pair_id, word1, word2])

    print(f"  Original pairs: {len(pairs)} → Filtered pairs: {len(filtered_pairs)}")

    n = len(filtered_pairs)
    if n == 0:
        print(f"  [SKIP] {file_name} - no pairs left after filtering")
        return

    # ── Run evaluation per layer ──────────────────────────────────────────────
    for layer in LAYER_NAMES:
        # file-specific embeddings — used only to check if pair keywords exist
        file_embeddings = load_keyword_embeddings(file_name, layer)

        # global corpus — used for similarity search (all keywords across all BATS files)
        corpus = global_embeddings[layer]

        if len(corpus) == 0:
            print(f"  [SKIP] {file_name} / {layer} - no global embeddings found")
            continue

        # rank_matrix[i][j] = rank of filtered_pair i's word1
        # when using filtered_pair j as the analogy reference
        rank_matrix = [[None] * n for _ in range(n)]

        for i, (word1, word2) in enumerate(filtered_pairs):
            if word1 not in file_embeddings or word2 not in file_embeddings:
                continue

            for j, (ref_word1, ref_word2) in enumerate(filtered_pairs):
                if ref_word1 not in file_embeddings or ref_word2 not in file_embeddings:
                    continue

                # analogy formula: predicted_word1 = ref_word1 - ref_word2 + word2
                # when i == j (self-pair): word1 - word2 + word2 = word1 → rank 1
                predicted = file_embeddings[ref_word1] - file_embeddings[ref_word2] + file_embeddings[word2]

                # similarity search against global corpus
                rank = cosine_rank(predicted, corpus, word1)
                rank_matrix[i][j] = rank

        # ── Save crosstab CSV (named rows/cols) ──────────────────────────────
        pair_labels = [f"{w1}-{w2}" for w1, w2 in filtered_pairs]
        crosstab_path = os.path.join(out_dir, f"eval_{layer}_crosstab.csv")
        with open(crosstab_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([""] + pair_labels)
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
    expected_files = ["lookup_table.csv", "filtered_lookup_table.csv"]
    for layer in LAYER_NAMES:
        expected_files.append(f"eval_{layer}_crosstab.csv")
        expected_files.append(f"eval_{layer}_flat.csv")
    return all(os.path.exists(os.path.join(out_dir, f)) for f in expected_files)


if __name__ == "__main__":

    # Load global corpus once — all keywords across all context_trees/ folders
    # Reused for every BATS file and every layer during similarity search
    print("Loading global corpus for all 6 layers...")
    global_embeddings = {layer: load_all_embeddings(layer) for layer in LAYER_NAMES}
    for layer in LAYER_NAMES:
        print(f"  {layer}: {len(global_embeddings[layer])} keywords")
    print()

    for category in sorted(os.listdir(BATS_PATH)):
        category_path = os.path.join(BATS_PATH, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")

        for txt_file in sorted(os.listdir(category_path)):
            if not txt_file.endswith(".txt"):
                continue

            txt_path = os.path.join(category_path, txt_file)
            file_name = txt_file.split("[")[1].split("]")[0]
            out_dir = os.path.join(OUTPUT_DIR, category, file_name)

            if is_already_done(out_dir):
                print(f"  [SKIP] {file_name} - already complete")
                continue

            print(f"  Processing: {file_name}")
            evaluate_file(txt_path, file_name, out_dir, global_embeddings)

    print("\nAll done!")