"""
Validate Pipeline Completeness
================================
Checks that every keyword folder in output_trees/ has all required files:
    - tree.json
    - 6 layer embedding files (embdng_tree_v2_*.json)
    - final_embedding.json

Usage:
    python files_check_before_evaluation.py
"""

import os

BASE_DIR = "output_trees"
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def get_required_files():
    """List of all files expected inside each keyword folder."""
    files = ["tree.json"]
    files += [f"embdng_tree_v2_{layer}.json" for layer in LAYER_NAMES]
    files += ["final_embedding.json"]
    return files


def validate(BASE_DIR):
    """
    Walk every file_name/keyword folder in BASE_DIR and check required files exist.

    Returns:
        complete (int): count of fully complete keyword folders
        missing (dict): { "file_name/keyword": [missing_file1, missing_file2, ...] }
    """
    required_files = get_required_files()
    complete = 0
    missing = {}

    for file_name in sorted(os.listdir(BASE_DIR)):
        file_path = os.path.join(BASE_DIR, file_name)
        if not os.path.isdir(file_path):
            continue

        for keyword in sorted(os.listdir(file_path)):
            keyword_path = os.path.join(file_path, keyword)
            if not os.path.isdir(keyword_path):
                continue

            # Check which required files are missing for this keyword
            missing_files = [
                f for f in required_files
                if not os.path.exists(os.path.join(keyword_path, f))
            ]

            if missing_files:
                missing[f"{file_name}/{keyword}"] = missing_files
            else:
                complete += 1

    return complete, missing


if __name__ == "__main__":
    complete, missing = validate(BASE_DIR)

    print(f"Complete keywords: {complete}")
    print(f"Incomplete keywords: {len(missing)}")

    if missing:
        print("\nKeywords missing files:")
        for keyword_path, files in missing.items():
            print(f"  {keyword_path}: {files}")
