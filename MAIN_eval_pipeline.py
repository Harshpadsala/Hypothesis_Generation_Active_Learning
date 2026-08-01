"""
MAIN - Evaluation Pipeline
============================
Single entry point for the full evaluation pipeline:

    Step 1 - Validate:  check all keywords in output_trees/ have required files
    Step 2 - Evaluate:  build N x N rank matrices, decide forward/reverse per file
    Step 3 - Summarize: compute stats for all results (Evaluation_BATS/)

Usage:
    python MAIN_eval_pipeline.py
"""

import os
import csv
from datetime import datetime
import files_check_before_evaluation as validator
import Evaluate_BATS as evaluator
import summarise_BATS_results as summariser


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
            summariser.save_csv(per_layer_rows[layer], out_path,
                                fieldnames=["file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
            print(f"    [SAVED] summary_{layer}.csv")
            for row in per_layer_rows[layer]:
                global_per_layer_rows[layer].append({"category": category, **row})

        if all_layers_rows:
            out_path = os.path.join(category_path, "summary_all_layers.csv")
            summariser.save_csv(all_layers_rows, out_path,
                                fieldnames=["file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
            print(f"    [SAVED] summary_all_layers.csv")
            for row in all_layers_rows:
                global_all_layers_rows.append({"category": category, **row})

    print("\n  Saving top-level summary files...")
    for layer in summariser.LAYER_NAMES:
        if not global_per_layer_rows[layer]:
            continue
        out_path = os.path.join(eval_dir, f"summary_all_categories_{layer}.csv")
        summariser.save_csv(global_per_layer_rows[layer], out_path,
                            fieldnames=["category", "file_name", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
        print(f"    [SAVED] summary_all_categories_{layer}.csv")

    if global_all_layers_rows:
        out_path = os.path.join(eval_dir, "summary_all_categories_all_layers.csv")
        summariser.save_csv(global_all_layers_rows, out_path,
                            fieldnames=["category", "file_name", "layer", "mean", "variance", "std", "min", "q1", "median", "q3", "max"])
        print(f"    [SAVED] summary_all_categories_all_layers.csv")


def run():

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # -- Step 1: Validate -----------------------------------------------------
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

    # -- Step 2: Evaluate -----------------------------------------------------
    print("=" * 60)
    print("Step 2: Running evaluation (forward/reverse decided per file)...")
    print("=" * 60)

    print("Loading global corpus for all 6 layers...")
    global_embeddings = {layer: evaluator.load_all_embeddings(layer) for layer in evaluator.LAYER_NAMES}
    for layer in evaluator.LAYER_NAMES:
        print(f"  {layer}: {len(global_embeddings[layer])} keywords")
    print()

    os.makedirs(evaluator.OUTPUT_DIR, exist_ok=True)
    report_rows = []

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

            print(f"  Processing: {file_name}")
            result = evaluator.evaluate_file(txt_path, file_name, global_embeddings)

            if result:
                report_rows.append({
                    "category": category,
                    "file_name": file_name,
                    "decision": result["decision"],
                    "repeated_word2_values": result["repeated_word2_values"],
                })

    with open(evaluator.DECISION_REPORT, "w", newline="") as f:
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
    print("Step 3: Summary statistics...")
    print("=" * 60)
    run_summary(evaluator.OUTPUT_DIR)

    end_time = datetime.now()
    print("\n" + "=" * 60)
    print("Evaluation pipeline finished successfully.")
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {str(end_time - start_time).split('.')[0]}")
    print("=" * 60)


if __name__ == "__main__":
    run()