"""
build_medical_trees.py

Builds a medical word bank and medical context trees from definitions
that already exist: no clustering, no retrieval, no LLM calls.

1. Medical word bank, medical_word_bank/<keyword>/definition.json, one per
   word bank keyword with a definition.json:
       - the regenerated medical definition (word_medical_definition.json,
         regenerate_medical_definitions.py) when it was generated
         successfully (status "defined" in
         medical_definitions/medical_definition_results.csv): its
         definition and its children;
       - otherwise a copy of the original word_bank/<keyword>/definition.json:
         keywords that were already labelled strictly_medical, root
         keywords, and the 57 keywords whose medical generation failed
         (no_medical_evidence, too_few_children, keyword_missing).
   Same fields as word_bank definition.json, plus "source" ("medical" or
   "original"); a medical entry also keeps "old_definition". Only
   definition.json is written; the original word bank is only read.

2. Medical context trees, medical_context_trees/<root>/tree.json, one per
   root that has context_trees/<root>/tree.json, same shape and same rules
   as build_context_tree.py: breadth-first from the root, depth 1 to 3
   (DEPTH_CAP), a node's children are its word bank entry's children, a
   keyword that recurs in the tree is a node at each place but is
   expanded only at its first occurrence ("duplicate"), and nodes whose
   keyword has no definition are removed. The only difference is that
   the entries come from the medical word bank. A new child named by a
   medical definition that is not in the word bank has no definition, so
   it is removed (1,662 such keywords; they can only be at depth 3, under
   a regenerated depth 2 keyword).

Logs:
    logs/medical_word_bank_log.csv  keyword, source, note
    logs/medical_tree_log.csv       root, n_nodes, n_nodes_original, n_depth2, n_depth2_original,
                                    n_medical_nodes, n_removed_undefined

Run directly (research311 environment, no GPU):

    python build_medical_trees.py

Author: Harsh Padsala
Date: 2026-11-30
"""

import json
import os
import time
from collections import deque

import pandas as pd

from build_context_tree import CONTEXT_TREES_DIR, DEPTH_CAP, WORD_BANK_DIR

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MEDICAL_WORD_BANK_DIR = "medical_word_bank"
MEDICAL_TREES_DIR = "medical_context_trees"
MEDICAL_FILE = "word_medical_definition.json"
RESULTS_PATH = os.path.join("medical_definitions", "medical_definition_results.csv")
WORD_BANK_LOG_PATH = os.path.join("logs", "medical_word_bank_log.csv")
TREE_LOG_PATH = os.path.join("logs", "medical_tree_log.csv")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_medical_word_bank():
    """Writes medical_word_bank/<k>/definition.json for every word bank keyword.

    Returns
    -------
    dict[str, dict]
        {keyword: entry}
    """
    results = pd.read_csv(RESULTS_PATH)
    status = dict(zip(results["keyword"], results["status"]))
    entries, rows = {}, []
    for keyword in sorted(os.listdir(WORD_BANK_DIR)):
        original_path = os.path.join(WORD_BANK_DIR, keyword, "definition.json")
        if not os.path.isfile(original_path):
            continue
        with open(original_path) as f:
            entry = json.load(f)
        note = ""
        if status.get(keyword) == "defined":
            with open(os.path.join(WORD_BANK_DIR, keyword, MEDICAL_FILE)) as f:
                medical = json.load(f)
            entry = {"keyword": keyword, "definition": medical["definition"],
                     "context_level_used": medical["context_level_used"],
                     "keyword_verified": medical["keyword_verified"], "children": medical["children"],
                     "search_forms": medical["search_forms"], "search_phrase": medical["search_phrase"],
                     "source": "medical", "old_definition": medical["old_definition"]}
        else:
            entry = {**entry, "source": "original"}
            if keyword in status:
                note = f"medical generation failed: {status[keyword]}"
        os.makedirs(os.path.join(MEDICAL_WORD_BANK_DIR, keyword), exist_ok=True)
        with open(os.path.join(MEDICAL_WORD_BANK_DIR, keyword, "definition.json"), "w") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)
        entries[keyword] = entry
        rows.append({"keyword": keyword, "source": entry["source"], "note": note})

    word_bank_log = pd.DataFrame(rows, columns=["keyword", "source", "note"])
    word_bank_log.to_csv(WORD_BANK_LOG_PATH, index=False)
    log(f"medical word bank: {len(word_bank_log):,} keywords, {word_bank_log['source'].value_counts().to_dict()}, "
        f"{(word_bank_log['note'] != '').sum()} failed medical generations kept original; log: {WORD_BANK_LOG_PATH}")
    return entries


def has_definition(entries, keyword):
    definition = entries.get(keyword, {}).get("definition")
    return isinstance(definition, str) and bool(definition.strip())


def build_tree(root, entries):
    """build_context_tree.build_context_tree without LLM calls: BFS over
    `entries`, then definitions filled in and undefined nodes removed."""
    root_node = {"keyword": root, "depth": 1, "children": []}
    visited = {root}
    queue = deque([root_node])
    while queue:
        node = queue.popleft()
        if node["depth"] >= DEPTH_CAP or not has_definition(entries, node["keyword"]):
            continue
        for child_keyword in entries[node["keyword"]]["children"]:
            is_duplicate = child_keyword in visited
            child = {"keyword": child_keyword, "depth": node["depth"] + 1, "children": [], "duplicate": is_duplicate}
            node["children"].append(child)
            if not is_duplicate:
                visited.add(child_keyword)
                queue.append(child)

    n_removed = 0

    def finish(node):  # fill_definitions + remove_undefined_children
        nonlocal n_removed
        node["definition"] = entries[node["keyword"]]["definition"] if has_definition(entries, node["keyword"]) else None
        kept = []
        for child in node["children"]:
            if has_definition(entries, child["keyword"]):
                kept.append(child)
            else:
                n_removed += 1  # an undefined node is never expanded, so it has no children
        node["children"] = kept
        for child in kept:
            finish(child)

    finish(root_node)
    return root_node, n_removed


def nodes(node):
    yield node
    for child in node.get("children", []):
        yield from nodes(child)


def main():
    run_start = time.time()
    entries = build_medical_word_bank()

    rows = []
    for root in sorted(os.listdir(CONTEXT_TREES_DIR)):
        original_path = os.path.join(CONTEXT_TREES_DIR, root, "tree.json")
        if not os.path.exists(original_path):
            continue
        with open(original_path) as f:
            original = list(nodes(json.load(f)))
        tree, n_removed = build_tree(root, entries)
        os.makedirs(os.path.join(MEDICAL_TREES_DIR, root), exist_ok=True)
        with open(os.path.join(MEDICAL_TREES_DIR, root, "tree.json"), "w") as f:
            json.dump(tree, f, indent=2, ensure_ascii=False)
        medical = list(nodes(tree))
        rows.append({"root": root, "n_nodes": len(medical), "n_nodes_original": len(original),
                     "n_depth2": sum(n["depth"] == 2 for n in medical),
                     "n_depth2_original": sum(n["depth"] == 2 for n in original),
                     "n_medical_nodes": sum(entries[n["keyword"]].get("source") == "medical" for n in medical),
                     "n_removed_undefined": n_removed})

    tree_log = pd.DataFrame(rows)
    tree_log.to_csv(TREE_LOG_PATH, index=False)
    changed = (tree_log["n_nodes"] != tree_log["n_nodes_original"]).sum()
    log(f"medical context trees: {len(tree_log):,} saved in {MEDICAL_TREES_DIR}/; median nodes {tree_log['n_nodes'].median():.0f} "
        f"(original {tree_log['n_nodes_original'].median():.0f}); {changed:,} trees changed size; "
        f"{tree_log['n_medical_nodes'].sum():,} nodes use a medical definition; "
        f"{tree_log['n_removed_undefined'].sum():,} undefined nodes removed; log: {TREE_LOG_PATH}; "
        f"total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
