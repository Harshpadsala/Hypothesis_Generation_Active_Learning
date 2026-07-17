"""
MAIN - Evaluation Pipeline
============================
Entry point that runs the full evaluation pipeline in sequence:

    Step 1 — Validate: check all keywords have required files before evaluating
    Step 2 — Evaluate: build N x N rank matrices for all BATS files and layers
    Step 3 — Summarize: compute mean, variance, std, 5-point summary stats

Usage:
    python MAIN_eval_pipeline.py

Make sure embedding pipeline has been run first and context_trees/ is populated.
"""

import os
import files_check_before_evaluation as validator
import Evaluate_BATS as evaluator
import summarise_BATS_results as summariser


def run_evaluation():

    # ── Step 1: Validate ─────────────────────────────────────────────────────
    # Check that every keyword folder has all required files before evaluating.
    # Aborts if anything is missing so we don't run evaluation on incomplete data.
    print("=" * 60)
    print("Step 1: Validating pipeline completeness...")
    print("=" * 60)

    complete, missing = validator.validate(validator.BASE_DIR)

    print(f"Complete keywords:   {complete}")
    print(f"Incomplete keywords: {len(missing)}")

    if missing:
        print("\nKeywords missing files (will be skipped during evaluation):")
        for keyword_path, files in missing.items():
            print(f"  {keyword_path}: {files}")

    print("\nProceeding to evaluation...\n")

    # ── Step 2: Evaluate ─────────────────────────────────────────────────────
    # For each BATS file and each of the 6 layers, build the N x N rank matrix
    # and save crosstab + flat CSVs. Skips files already fully processed.
    print("=" * 60)
    print("Step 2: Running pairwise analogy evaluation...")
    print("=" * 60)

    # Load global corpus once — all keywords across all context_trees/ folders
    # Reused for every BATS file and every layer during similarity search
    print("Loading global corpus for all 6 layers...")
    global_embeddings = {layer: evaluator.load_all_embeddings(layer) for layer in evaluator.LAYER_NAMES}
    for layer in evaluator.LAYER_NAMES:
        print(f"  {layer}: {len(global_embeddings[layer])} keywords")
    print()

    for category in sorted(os.listdir(evaluator.BATS_PATH)):
        category_path = os.path.join(evaluator.BATS_PATH, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")

        for txt_file in sorted(os.listdir(category_path)):
            if not txt_file.endswith(".txt"):
                continue

            txt_path = os.path.join(category_path, txt_file)
            file_name = txt_file.split("[")[1].split("]")[0]
            out_dir = os.path.join(evaluator.OUTPUT_DIR, category, file_name)

            if evaluator.is_already_done(out_dir):
                print(f"  [SKIP] {file_name} - already complete")
                continue

            print(f"  Processing: {file_name}")
            evaluator.evaluate_file(txt_path, file_name, out_dir, global_embeddings)

    print("\n[OK] Evaluation complete.\n")

    # ── Step 3: Summarize ────────────────────────────────────────────────────
    # Read flat CSVs, compute stats per file per layer, save summary CSVs
    # at both category level and top-level across all 4 categories.
    print("=" * 60)
    print("Step 3: Computing summary statistics...")
    print("=" * 60)

    global_per_layer_rows = {layer: [] for layer in summariser.LAYER_NAMES}
    global_all_layers_rows = []

    for category in sorted(os.listdir(summariser.EVAL_DIR)):
        category_path = os.path.join(summariser.EVAL_DIR, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")

        per_layer_rows, all_layers_rows = summariser.process_category(category_path)

        for layer in summariser.LAYER_NAMES:
            if len(per_layer_rows[layer]) == 0:
                continue
            out_path = os.path.join(category_path, f"summary_{layer}.csv")
            summariser.save_csv(
                per_layer_rows[layer], out_path,
                fieldnames=["file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
            )
            print(f"  [SAVED] summary_{layer}.csv")
            for row in per_layer_rows[layer]:
                global_per_layer_rows[layer].append({"category": category, **row})

        if len(all_layers_rows) > 0:
            out_path = os.path.join(category_path, "summary_all_layers.csv")
            summariser.save_csv(
                all_layers_rows, out_path,
                fieldnames=["file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
            )
            print(f"  [SAVED] summary_all_layers.csv")
            for row in all_layers_rows:
                global_all_layers_rows.append({"category": category, **row})

    # Save top-level files across all 4 categories
    print("\nSaving top-level summary files...")
    for layer in summariser.LAYER_NAMES:
        if len(global_per_layer_rows[layer]) == 0:
            continue
        out_path = os.path.join(summariser.EVAL_DIR, f"summary_all_categories_{layer}.csv")
        summariser.save_csv(
            global_per_layer_rows[layer], out_path,
            fieldnames=["category", "file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
        )
        print(f"  [SAVED] summary_all_categories_{layer}.csv")

    if len(global_all_layers_rows) > 0:
        out_path = os.path.join(summariser.EVAL_DIR, "summary_all_categories_all_layers.csv")
        summariser.save_csv(
            global_all_layers_rows, out_path,
            fieldnames=["category", "file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"]
        )
        print(f"  [SAVED] summary_all_categories_all_layers.csv")

    print("\n[OK] Summary complete.")
    print("\n" + "=" * 60)
    print("Evaluation pipeline finished successfully.")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()