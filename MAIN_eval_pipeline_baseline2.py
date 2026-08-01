"""
MAIN - Evaluation Pipeline Baseline 2
=======================================
Runs evaluation pipeline for baseline 2 embeddings.

Baseline 2: keyword embedded within its LLM-generated definition (root node
of the context tree). Extracted from embdng_tree_v2_<layer>.json, root key
is "keyword||None". Represents keyword in context of its definition only —
no hierarchical tree, no depth weighting.

Direction decided per file based on word2 repetition in filtered pairs:
    - No repeated word2 -> FORWARD
    - Repeated word2    -> REVERSE

All results saved to single folder: eval_output_baseline2/<category>/<file_name>/
Decision report saved at: eval_output_baseline2/decision_report.csv

Steps:
    Step 1 - Evaluate: build N x N rank matrices for all BATS files and layers
    Step 2 - Summarize all results

Usage:
    python MAIN_eval_pipeline_baseline2.py
"""

import os
import csv
import json
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import summarise_BATS_results as summariser

# -- Config -------------------------------------------------------------------
BATS_PATH         = "BATS_3.0"
CONTEXT_TREES_DIR = "output_trees"
OUTPUT_DIR        = "eval_output_baseline2"
DECISION_REPORT   = os.path.join(OUTPUT_DIR, "decision_report.csv")
LAYER_NAMES       = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


# -- Helpers ------------------------------------------------------------------

def normalize(vec):
    """L2-normalize a vector. Returns same vector if zero norm."""
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def load_pairs(txt_path):
    """
    Load word pairs from a BATS txt file.
    Only the first right-side variant is used.

    Returns:
        list of (word1, word2) tuples
    """
    pairs = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            word1 = parts[0].strip().lower()
            word2 = parts[1].split("/")[0].strip().lower()
            pairs.append((word1, word2))
    return pairs


def filter_pairs(pairs):
    """
    Remove any pair where word1 appears as word2 elsewhere in the file.

    Args:
        pairs (list of (word1, word2))

    Returns:
        list of filtered (word1, word2)
    """
    all_word2s = {word2 for _, word2 in pairs}
    return [(word1, word2) for word1, word2 in pairs if word1 not in all_word2s]


def find_repeated_word2s(pairs):
    """
    Find word2 values that appear more than once across pairs.

    Args:
        pairs (list of (word1, word2))

    Returns:
        list of repeated word2 values (sorted)
    """
    counts = Counter(word2 for _, word2 in pairs)
    return sorted(w for w, c in counts.items() if c > 1)


def load_keyword_embeddings(file_name, layer):
    """
    Load and L2-normalize baseline2 embeddings for every keyword in a BATS file.
    Reads from baseline2_embedding.json in output_trees/.

    Args:
        file_name (str): BATS file folder name (e.g. "male - female")
        layer (str): which layer to load

    Returns:
        dict: { keyword: normalized_vector }
    """
    embeddings = {}
    file_path = os.path.join(CONTEXT_TREES_DIR, file_name)

    if not os.path.isdir(file_path):
        return embeddings

    for keyword in os.listdir(file_path):
        keyword_path = os.path.join(file_path, keyword)
        emb_file = os.path.join(keyword_path, "baseline2_embedding.json")

        if not os.path.exists(emb_file):
            continue

        with open(emb_file, "r") as f:
            data = json.load(f)

        if keyword in data and layer in data[keyword]:
            vec = np.array(data[keyword][layer])
            embeddings[keyword] = normalize(vec)

    return embeddings


def load_all_embeddings(layer):
    """
    Load and L2-normalize baseline2 embeddings for ALL keywords across ALL folders.
    Builds the global corpus used for similarity search.

    Args:
        layer (str): which layer to load

    Returns:
        dict: { keyword: normalized_vector }
    """
    embeddings = {}

    for file_name in os.listdir(CONTEXT_TREES_DIR):
        file_path = os.path.join(CONTEXT_TREES_DIR, file_name)
        if not os.path.isdir(file_path):
            continue

        for keyword in os.listdir(file_path):
            keyword_path = os.path.join(file_path, keyword)
            emb_file = os.path.join(keyword_path, "baseline2_embedding.json")

            if not os.path.exists(emb_file):
                continue

            with open(emb_file, "r") as f:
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
        corpus (dict): { keyword: normalized_vector }
        true_keyword (str): keyword we expect at the top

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


def is_already_done(out_dir):
    """Check if all expected output files exist for this BATS file."""
    if not os.path.isdir(out_dir):
        return False
    expected = ["lookup_table.csv", "filtered_lookup_table.csv"]
    for layer in LAYER_NAMES:
        expected.append(f"eval_{layer}_crosstab.csv")
        expected.append(f"eval_{layer}_flat.csv")
    return all(os.path.exists(os.path.join(out_dir, f)) for f in expected)


def evaluate_file(txt_path, file_name, global_embeddings):
    """
    Run the full N x N evaluation for one BATS file across all 6 layers.

    Steps:
        1. Load pairs
        2. Filter pairs -> save lookup tables
        3. Check word2 repetition -> decide forward or reverse
        4. Run eval per layer using cosine_rank
        5. Save crosstab + flat CSVs to eval_output_baseline2/<category>/<file_name>/

    Args:
        txt_path (str): path to BATS .txt file
        file_name (str): clean file name (e.g. "male - female")
        global_embeddings (dict): { layer: { keyword: normalized_vector } }

    Returns:
        dict: { decision, repeated_word2_values } or None if skipped
    """
    pairs = load_pairs(txt_path)
    if len(pairs) == 0:
        print(f"  [SKIP] {file_name} - no pairs found")
        return None

    # -- Filter pairs ---------------------------------------------------------
    filtered_pairs = filter_pairs(pairs)

    # -- Decide direction -----------------------------------------------------
    repeated_word2s = find_repeated_word2s(filtered_pairs)
    direction = "reverse" if repeated_word2s else "forward"

    # -- Single output folder -------------------------------------------------
    category = os.path.basename(os.path.dirname(txt_path))
    out_dir = os.path.join(OUTPUT_DIR, category, file_name)

    if is_already_done(out_dir):
        print(f"  [SKIP] {file_name} - already complete ({direction})")
        return {
            "decision": direction,
            "repeated_word2_values": "; ".join(repeated_word2s),
        }

    os.makedirs(out_dir, exist_ok=True)

    # -- Save lookup tables ---------------------------------------------------
    lookup_path = os.path.join(out_dir, "lookup_table.csv")
    with open(lookup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "word1", "word2"])
        for pair_id, (word1, word2) in enumerate(pairs):
            writer.writerow([pair_id, word1, word2])

    filtered_lookup_path = os.path.join(out_dir, "filtered_lookup_table.csv")
    with open(filtered_lookup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "word1", "word2"])
        for pair_id, (word1, word2) in enumerate(filtered_pairs):
            writer.writerow([pair_id, word1, word2])

    print(f"  [{direction.upper()}] {file_name} - original: {len(pairs)} -> filtered: {len(filtered_pairs)}")
    if repeated_word2s:
        print(f"    repeated word2s: {'; '.join(repeated_word2s)}")

    n = len(filtered_pairs)
    if n == 0:
        print(f"  [SKIP] {file_name} - no pairs left after filtering")
        return None

    # -- Run evaluation per layer ---------------------------------------------
    for layer in LAYER_NAMES:
        file_embeddings = load_keyword_embeddings(file_name, layer)
        corpus = global_embeddings[layer]

        if len(corpus) == 0:
            print(f"    [SKIP] {layer} - no global embeddings found")
            continue

        rank_matrix = [[None] * n for _ in range(n)]

        for i, (word1, word2) in enumerate(filtered_pairs):
            if word1 not in file_embeddings or word2 not in file_embeddings:
                continue

            for j, (ref_word1, ref_word2) in enumerate(filtered_pairs):
                if ref_word1 not in file_embeddings or ref_word2 not in file_embeddings:
                    continue

                if direction == "forward":
                    # predicted_word1 = ref_word1 - ref_word2 + word2 -> search for word1
                    # self-pair: word1 - word2 + word2 = word1 -> rank 1
                    predicted = file_embeddings[ref_word1] - file_embeddings[ref_word2] + file_embeddings[word2]
                    rank = cosine_rank(predicted, corpus, word1)
                else:
                    # predicted_word2 = ref_word2 - ref_word1 + word1 -> search for word2
                    # self-pair: word2 - word1 + word1 = word2 -> rank 1
                    predicted = file_embeddings[ref_word2] - file_embeddings[ref_word1] + file_embeddings[word1]
                    rank = cosine_rank(predicted, corpus, word2)

                rank_matrix[i][j] = rank

        # -- Save crosstab CSV ------------------------------------------------
        pair_labels = [f"{w1}-{w2}" for w1, w2 in filtered_pairs]
        crosstab_path = os.path.join(out_dir, f"eval_{layer}_crosstab.csv")
        with open(crosstab_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([""] + pair_labels)
            for i, row_label in enumerate(pair_labels):
                writer.writerow([row_label] + [rank_matrix[i][j] for j in range(n)])

        # -- Save flat CSV ----------------------------------------------------
        flat_path = os.path.join(out_dir, f"eval_{layer}_flat.csv")
        with open(flat_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pair_id_i", "pair_id_j", "rank"])
            for i in range(n):
                for j in range(n):
                    writer.writerow([i, j, rank_matrix[i][j]])

        print(f"    [SAVED] {layer} - crosstab + flat CSVs")

    return {
        "decision": direction,
        "repeated_word2_values": "; ".join(repeated_word2s),
    }


# -- Summary ------------------------------------------------------------------

def run_summary(eval_dir):
    """
    Compute summary statistics for all flat CSVs in eval_dir.
    Saves per-category and top-level summary CSVs.

    Args:
        eval_dir (str): root folder containing category subfolders
    """
    global_per_layer_rows = {layer: [] for layer in summariser.LAYER_NAMES}
    global_all_layers_rows = []

    for category in sorted(os.listdir(eval_dir)):
        category_path = os.path.join(eval_dir, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\n  Category: {category}")

        per_layer_rows, all_layers_rows = summariser.process_category(category_path)

        for layer in summariser.LAYER_NAMES:
            if len(per_layer_rows[layer]) == 0:
                continue
            out_path = os.path.join(category_path, f"summary_{layer}.csv")
            summariser.save_csv(
                per_layer_rows[layer], out_path,
                fieldnames=["file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
            )
            print(f"    [SAVED] summary_{layer}.csv")
            for row in per_layer_rows[layer]:
                global_per_layer_rows[layer].append({"category": category, **row})

        if all_layers_rows:
            out_path = os.path.join(category_path, "summary_all_layers.csv")
            summariser.save_csv(
                all_layers_rows, out_path,
                fieldnames=["file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
            )
            print(f"    [SAVED] summary_all_layers.csv")
            for row in all_layers_rows:
                global_all_layers_rows.append({"category": category, **row})

    print("\n  Saving top-level summary files...")
    for layer in summariser.LAYER_NAMES:
        if not global_per_layer_rows[layer]:
            continue
        out_path = os.path.join(eval_dir, f"summary_all_categories_{layer}.csv")
        summariser.save_csv(
            global_per_layer_rows[layer], out_path,
            fieldnames=["category", "file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
        )
        print(f"    [SAVED] summary_all_categories_{layer}.csv")

    if global_all_layers_rows:
        out_path = os.path.join(eval_dir, "summary_all_categories_all_layers.csv")
        summariser.save_csv(
            global_all_layers_rows, out_path,
            fieldnames=["category", "file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
        )
        print(f"    [SAVED] summary_all_categories_all_layers.csv")


# -- MAIN ---------------------------------------------------------------------

def run():

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # -- Step 1: Load global corpus -------------------------------------------
    print("=" * 60)
    print("Loading global corpus (baseline2, all 6 layers)...")
    print("=" * 60)
    global_embeddings = {layer: load_all_embeddings(layer) for layer in LAYER_NAMES}
    for layer in LAYER_NAMES:
        print(f"  {layer}: {len(global_embeddings[layer])} keywords")
    print()

    # -- Step 2: Evaluate -----------------------------------------------------
    print("=" * 60)
    print("Step 1: Evaluating (forward/reverse decided per file)...")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_rows = []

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

            print(f"  Processing: {file_name}")
            result = evaluate_file(txt_path, file_name, global_embeddings)

            if result:
                report_rows.append({
                    "category": category,
                    "file_name": file_name,
                    "decision": result["decision"],
                    "repeated_word2_values": result["repeated_word2_values"],
                })

    # Save decision report
    with open(DECISION_REPORT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "file_name", "decision", "repeated_word2_values"])
        writer.writeheader()
        writer.writerows(report_rows)

    forward_count = sum(1 for r in report_rows if r["decision"] == "forward")
    reverse_count = sum(1 for r in report_rows if r["decision"] == "reverse")
    print(f"\n[SAVED] decision_report.csv")
    print(f"  Forward: {forward_count} files")
    print(f"  Reverse: {reverse_count} files")
    print("\n[OK] Evaluation complete.\n")

    # -- Step 3: Summarize ----------------------------------------------------
    print("=" * 60)
    print("Step 2: Summary statistics...")
    print("=" * 60)
    run_summary(OUTPUT_DIR)

    end_time = datetime.now()
    print("\n" + "=" * 60)
    print("Baseline 2 evaluation pipeline finished successfully.")
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {str(end_time - start_time).split('.')[0]}")
    print("=" * 60)


if __name__ == "__main__":
    run()
