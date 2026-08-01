"""
BATS Rank Summary Statistics
==============================
Reads flat evaluation CSVs (eval_<layer>_flat.csv) and computes summary
statistics per file, per layer.

Diagonal entries (pair_id_i == pair_id_j) are excluded — self-pairs always
rank 1 and would artificially inflate performance.

Statistics computed: mean, variance, std, min, Q1, median, Q3, max

Usage:
    python summarise_BATS_results.py

Input:
    Evaluation_BATS/<category>/<file_name>/eval_<layer>_flat.csv

Output:
    Evaluation_BATS/<category>/summary_<layer>.csv
    Evaluation_BATS/<category>/summary_all_layers.csv
    Evaluation_BATS/summary_all_categories_<layer>.csv
    Evaluation_BATS/summary_all_categories_all_layers.csv
"""

import os
import csv
import numpy as np

EVAL_DIR   = "Evaluation_BATS"
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def load_ranks(flat_csv_path):
    """
    Load rank values from a flat CSV, excluding diagonal (self-pair) entries.

    Args:
        flat_csv_path (str): path to eval_<layer>_flat.csv

    Returns:
        list of int: all valid, non-diagonal, non-None rank values
    """
    ranks = []
    with open(flat_csv_path, "r") as f:
        for row in csv.DictReader(f):
            if row["pair_id_i"] == row["pair_id_j"]:
                continue
            if row["rank"] in ("", "None"):
                continue
            ranks.append(int(row["rank"]))
    return ranks


def compute_stats(ranks):
    """
    Compute summary statistics for a list of ranks.

    Args:
        ranks (list of int)

    Returns:
        dict: { mean, variance, std, min, q1, median, q3, max } or None if empty
    """
    if len(ranks) == 0:
        return None
    arr = np.array(ranks)
    return {
        "mean":     np.mean(arr),
        "variance": np.var(arr),
        "std":      np.std(arr),
        "min":      np.min(arr),
        "q1":       np.percentile(arr, 25),
        "median":   np.median(arr),
        "q3":       np.percentile(arr, 75),
        "max":      np.max(arr),
    }


def process_category(category_path):
    """
    Compute stats for every file in a category folder, across all 6 layers.

    Args:
        category_path (str): path to category folder

    Returns:
        per_layer_rows (dict): { layer: [{ file_name, stats... }] }
        all_layers_rows (list): [{ file_name, layer, stats... }]
    """
    per_layer_rows = {layer: [] for layer in LAYER_NAMES}
    all_layers_rows = []

    for file_name in sorted(os.listdir(category_path)):
        file_path = os.path.join(category_path, file_name)
        if not os.path.isdir(file_path):
            continue

        for layer in LAYER_NAMES:
            flat_csv_path = os.path.join(file_path, f"eval_{layer}_flat.csv")
            if not os.path.exists(flat_csv_path):
                continue

            ranks = load_ranks(flat_csv_path)
            stats = compute_stats(ranks)
            if stats is None:
                continue

            row = {"file_name": file_name, **stats}
            per_layer_rows[layer].append(row)
            all_layers_rows.append({"file_name": file_name, "layer": layer, **stats})

    return per_layer_rows, all_layers_rows


def save_csv(rows, out_path, fieldnames):
    """Save a list of dict rows to CSV with given column order."""
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":

    global_per_layer_rows = {layer: [] for layer in LAYER_NAMES}
    global_all_layers_rows = []

    for category in sorted(os.listdir(EVAL_DIR)):
        category_path = os.path.join(EVAL_DIR, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")

        per_layer_rows, all_layers_rows = process_category(category_path)

        for layer in LAYER_NAMES:
            if len(per_layer_rows[layer]) == 0:
                continue
            out_path = os.path.join(category_path, f"summary_{layer}.csv")
            save_csv(per_layer_rows[layer], out_path,
                     fieldnames=["file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
            print(f"  [SAVED] summary_{layer}.csv ({len(per_layer_rows[layer])} files)")
            for row in per_layer_rows[layer]:
                global_per_layer_rows[layer].append({"category": category, **row})

        if all_layers_rows:
            out_path = os.path.join(category_path, "summary_all_layers.csv")
            save_csv(all_layers_rows, out_path,
                     fieldnames=["file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
            print(f"  [SAVED] summary_all_layers.csv ({len(all_layers_rows)} rows)")
            for row in all_layers_rows:
                global_all_layers_rows.append({"category": category, **row})

    print("\nSaving top-level summary files...")

    for layer in LAYER_NAMES:
        if not global_per_layer_rows[layer]:
            continue
        out_path = os.path.join(EVAL_DIR, f"summary_all_categories_{layer}.csv")
        save_csv(global_per_layer_rows[layer], out_path,
                 fieldnames=["category", "file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
        print(f"  [SAVED] summary_all_categories_{layer}.csv ({len(global_per_layer_rows[layer])} rows)")

    if global_all_layers_rows:
        out_path = os.path.join(EVAL_DIR, "summary_all_categories_all_layers.csv")
        save_csv(global_all_layers_rows, out_path,
                 fieldnames=["category", "file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
        print(f"  [SAVED] summary_all_categories_all_layers.csv ({len(global_all_layers_rows)} rows)")

    print("\nAll done!")