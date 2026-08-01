"""
Comprehensive BATS Coverage Report
=====================================
Answers the following questions:

1. How many keywords in BATS per file, category, and total
2. How many of those keywords appear in pairwise evaluation (first variant only)
3. How many keywords are in output_trees
4. How many BATS pairwise eval keywords are present/absent in output_trees
   and which files are missing
5. Do we have everything for baseline1, baseline2 and our approach
   (final_embedding.json) — report what is missing/ignored

Usage:
    python coverage_report.py

Input:
    BATS_3.0/<category>/<file>.txt
    output_trees/<domain>/<keyword>/
"""

import os
import json
from collections import defaultdict
from datetime import datetime

BATS_PATH        = "BATS_3.0"
OUTPUT_TREES_DIR = "output_trees"
LAYER_NAMES      = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def load_bats(bats_path):
    """
    Load all BATS pairs and keywords per file.

    Returns:
        files: { file_name: { "category": str, "pairs": [(w1,w2)], "all_keywords": set, "eval_keywords": set } }
    """
    files = {}
    for category in sorted(os.listdir(bats_path)):
        category_path = os.path.join(bats_path, category)
        if not os.path.isdir(category_path):
            continue
        for txt_file in sorted(os.listdir(category_path)):
            if not txt_file.endswith(".txt"):
                continue
            file_name = txt_file.split("[")[1].split("]")[0]
            pairs = []
            all_keywords = set()
            eval_keywords = set()   # first variant only
            with open(os.path.join(category_path, txt_file)) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) != 2:
                        continue
                    word1 = parts[0].strip().lower()
                    all_word2s = [w.strip().lower() for w in parts[1].split("/")]
                    word2_first = all_word2s[0]
                    pairs.append((word1, word2_first))
                    eval_keywords.add(word1)
                    eval_keywords.add(word2_first)
                    for w2 in all_word2s:
                        all_keywords.add(word1)
                        all_keywords.add(w2)
            files[file_name] = {
                "category":     category,
                "pairs":        pairs,
                "all_keywords": all_keywords,
                "eval_keywords": eval_keywords,
            }
    return files


def load_output_trees(output_trees_dir):
    """
    Load all keyword folders from output_trees and check which files exist.

    Returns:
        { domain: { keyword: { "has_tree", "has_emb", "has_final", "has_b1", "has_b2" } } }
    """
    tree_data = {}
    for domain in sorted(os.listdir(output_trees_dir)):
        domain_path = os.path.join(output_trees_dir, domain)
        if not os.path.isdir(domain_path):
            continue
        tree_data[domain] = {}
        for keyword in sorted(os.listdir(domain_path)):
            keyword_path = os.path.join(domain_path, keyword)
            if not os.path.isdir(keyword_path):
                continue
            tree_data[domain][keyword] = {
                "has_tree":  os.path.exists(os.path.join(keyword_path, "tree.json")),
                "has_emb":   all(os.path.exists(os.path.join(keyword_path, f"embdng_tree_v2_{l}.json")) for l in LAYER_NAMES),
                "has_final": os.path.exists(os.path.join(keyword_path, "final_embedding.json")),
                "has_b1":    os.path.exists(os.path.join(keyword_path, "baseline1_embedding.json")),
                "has_b2":    os.path.exists(os.path.join(keyword_path, "baseline2_embedding.json")),
            }
    return tree_data


def sep(char="─", n=60):
    return char * n


if __name__ == "__main__":

    start_time = datetime.now()
    print(f"Report generated: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(sep("=") + "\n")

    bats_files = load_bats(BATS_PATH)
    tree_data  = load_output_trees(OUTPUT_TREES_DIR)

    # Flatten output_trees into domain -> set of keywords
    tree_keywords = {domain: set(kws.keys()) for domain, kws in tree_data.items()}

    # ── Q1: Keywords in BATS per file, category, total ────────────────────────
    print("Q1: Keywords in BATS (all variants + first variant only)")
    print(sep())

    category_all   = defaultdict(lambda: {"all": 0, "eval": 0, "pairs": 0})
    grand_all_kw   = 0
    grand_eval_kw  = 0
    grand_pairs    = 0

    for file_name, info in sorted(bats_files.items(), key=lambda x: x[1]["category"]):
        category   = info["category"]
        n_all      = len(info["all_keywords"])
        n_eval     = len(info["eval_keywords"])
        n_pairs    = len(info["pairs"])
        category_all[category]["all"]   += n_all
        category_all[category]["eval"]  += n_eval
        category_all[category]["pairs"] += n_pairs
        grand_all_kw  += n_all
        grand_eval_kw += n_eval
        grand_pairs   += n_pairs
        print(f"  {file_name} ({category})")
        print(f"    All keywords (all variants): {n_all}  |  Eval keywords (first variant): {n_eval}  |  Pairs: {n_pairs}")

    print()
    for category, counts in sorted(category_all.items()):
        print(f"  [{category}] All kw: {counts['all']}  Eval kw: {counts['eval']}  Pairs: {counts['pairs']}")
    print(f"\n  GRAND TOTAL — All kw: {grand_all_kw}  Eval kw: {grand_eval_kw}  Pairs: {grand_pairs}")

    # ── Q2: Keywords appearing in pairwise evaluation ─────────────────────────
    print(f"\n\nQ2: Keywords in pairwise evaluation (first variant only)")
    print(sep())
    print(f"  Total eval keywords across all files: {grand_eval_kw}")
    print(f"  Total pairs: {grand_pairs}")
    print(f"  (Each file has 50 pairs = 100 keyword slots; some keywords repeat across files)")

    # ── Q3: Keywords in output_trees ──────────────────────────────────────────
    print(f"\n\nQ3: Keywords in output_trees")
    print(sep())

    total_in_trees = sum(len(kws) for kws in tree_keywords.values())
    print(f"  Total keyword folders in output_trees: {total_in_trees}")
    print(f"  Domains: {len(tree_keywords)}")

    # ── Q4: BATS eval keywords present/absent in output_trees ─────────────────
    print(f"\n\nQ4: BATS eval keywords — present/absent in output_trees")
    print(sep())

    total_present = 0
    total_absent  = 0
    absent_detail = []

    for file_name, info in sorted(bats_files.items(), key=lambda x: x[1]["category"]):
        domain    = file_name
        eval_kws  = info["eval_keywords"]
        in_tree   = tree_keywords.get(domain, set())
        present   = eval_kws & in_tree
        absent    = eval_kws - in_tree
        total_present += len(present)
        total_absent  += len(absent)
        if absent:
            absent_detail.append((file_name, info["category"], sorted(absent)))
        print(f"  {file_name}: {len(present)}/{len(eval_kws)} present  |  {len(absent)} absent")

    print(f"\n  TOTAL present: {total_present}  |  absent: {total_absent}")
    if absent_detail:
        print("\n  Keywords absent from output_trees:")
        for file_name, category, kws in absent_detail:
            print(f"    {file_name} ({category}): {kws}")

    # ── Q5: Embedding completeness for eval keywords ───────────────────────────
    print(f"\n\nQ5: Embedding completeness for BATS eval keywords")
    print(sep())
    print("  Checking: final_embedding.json (our approach), baseline1_embedding.json, baseline2_embedding.json")
    print()

    b1_missing  = []
    b2_missing  = []
    fin_missing = []
    all_complete = 0
    any_missing  = 0

    for file_name, info in sorted(bats_files.items(), key=lambda x: x[1]["category"]):
        domain   = file_name
        eval_kws = info["eval_keywords"]
        in_tree  = tree_keywords.get(domain, set())

        for kw in sorted(eval_kws):
            if kw not in in_tree:
                continue  # already reported as absent in Q4
            kw_info = tree_data[domain][kw]
            missing = []
            if not kw_info["has_final"]: missing.append("final_embedding.json")
            if not kw_info["has_b1"]:   missing.append("baseline1_embedding.json")
            if not kw_info["has_b2"]:   missing.append("baseline2_embedding.json")
            if missing:
                any_missing += 1
                if not kw_info["has_final"]: fin_missing.append(f"{domain}/{kw}")
                if not kw_info["has_b1"]:   b1_missing.append(f"{domain}/{kw}")
                if not kw_info["has_b2"]:   b2_missing.append(f"{domain}/{kw}")
            else:
                all_complete += 1

    print(f"  Complete (all 3 embeddings present): {all_complete}")
    print(f"  Missing at least 1 embedding:        {any_missing}")
    print(f"\n  Missing final_embedding.json (our approach): {len(fin_missing)}")
    for kw in fin_missing:
        print(f"    {kw}")
    print(f"\n  Missing baseline1_embedding.json: {len(b1_missing)}")
    for kw in b1_missing:
        print(f"    {kw}")
    print(f"\n  Missing baseline2_embedding.json: {len(b2_missing)}")
    for kw in b2_missing:
        print(f"    {kw}")

    end_time = datetime.now()
    print(f"\n{sep('=')}")
    print(f"Report complete. Time: {str(end_time - start_time).split('.')[0]}")