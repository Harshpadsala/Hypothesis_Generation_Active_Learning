"""
build_context_tree.py

Builds a hierarchical context tree for a root keyword: the root gets a
grounded definition via the full Stage 2 pipeline (cluster, context
windows, generate), its technical_keywords become child nodes, and
each child is expanded the same way, breadth-first, up to DEPTH_CAP.

Every keyword is grounded independently against the full corpus (not
restricted to a parent's evidence), using only intermediate context;
local context is not used for generation here, though
clusters_<keyword>.csv still carries both columns. Every keyword's
result is written once to a shared word bank, keyed by keyword name.
If a keyword is encountered again, whether in a later tree or a
repeated branch of the same tree, its word bank entry is reused rather
than regenerated.

Within a single tree, a keyword that recurs (appears as a child under
more than one node) is still shown as a node at each place it occurs,
but is only expanded (given children of its own) at the first
occurrence. This is tracked per tree via a visited set and is
independent of the word bank, which persists across all trees.

Word bank layout, one folder per keyword:
    word_bank/<keyword>/clusters_<keyword>.csv
        Same structure as build_cluster_representatives.py's output
        (chunk_text, intermediate_context, local_context columns).
    word_bank/<keyword>/generation_<keyword>.json
        Raw and parsed generation output from intermediate context.
    word_bank/<keyword>/definition.json
        {"keyword", "definition", "context_level_used", "children"}
        The structured record other keywords' tree-building reads.

Context tree output:
    context_trees/<root_keyword>/tree.json
        {"keyword", "depth", "definition", "children": [...]}
        Nodes reference word bank keywords; they do not duplicate the
        definition text inline beyond what's needed to read the tree
        without opening the word bank.

Run directly:

    python build_context_tree.py

Edit ROOT_KEYWORDS below to change which trees get built.

Author: Harsh Padsala
Updated: 2026-10-15 (log output reduced to timestamped one line messages with
the seconds of each step; banners and "Saved" or "Updated" lines removed)
"""

import os
import json
import time
from collections import deque

import pandas as pd

import build_cluster_representatives as build_reps
import add_context_windows as add_ctx
import generate_grounded_definitions as gen_def

WORD_BANK_DIR = "word_bank"
CONTEXT_TREES_DIR = "context_trees"

# Root keywords to build trees for. Edit this list to change what gets
# run, no command-line arguments needed.
ROOT_KEYWORDS = ["endometriosis","covid","ketamine","iodine","covid","hypertension"]

# Maximum number of technical_keywords that become child nodes per keyword.
MAX_CHILDREN = 5

# Tree depth cap. Root is depth 1; a node at DEPTH_CAP is still
# grounded and given a definition, but is not expanded further.
DEPTH_CAP = 4


def word_bank_dir_for(keyword):
    """Path to a keyword's word bank folder.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    str
    """
    return os.path.join(WORD_BANK_DIR, keyword)


def word_bank_definition_path(keyword):
    """Path to a keyword's structured definition.json.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    str
    """
    return os.path.join(word_bank_dir_for(keyword), "definition.json")


def word_bank_entry_exists(keyword):
    """Check whether a keyword already has a word bank entry.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    bool
    """
    return os.path.exists(word_bank_definition_path(keyword))


def load_word_bank_entry(keyword):
    """Load a keyword's structured definition.json.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    dict
        keyword, definition, context_level_used, children.
    """
    with open(word_bank_definition_path(keyword)) as f:
        return json.load(f)


def process_keyword_into_word_bank(keyword, model, tokenizer, device):
    """Ground `keyword` from scratch: cluster against the full corpus,
    add context windows, generate a definition from intermediate
    context, and write its word bank entry.

    clusters_<keyword>.csv keeps both intermediate_context and
    local_context columns (add_context_windows_to_csv writes both),
    but only intermediate_context is used for generation here.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    dict or None
        The structured word bank entry (same shape as
        load_word_bank_entry). None if no matches or no English
        abstracts were found for `keyword`, no entry is written in
        that case.
    """
    keyword_start = time.time()
    entry_dir = word_bank_dir_for(keyword)
    os.makedirs(entry_dir, exist_ok=True)

    representatives_df = build_reps.build_representatives_csv(keyword, output_dir=entry_dir)
    if representatives_df is None:
        return None

    add_ctx.add_context_windows_to_csv(keyword, cluster_dir=entry_dir)
    csv_path = os.path.join(entry_dir, f"clusters_{keyword}.csv")
    representatives_df = pd.read_csv(csv_path)

    evidence_rows = list(zip(representatives_df["doc_id"], representatives_df["intermediate_context"].fillna("")))
    generation_start = time.time()
    result = gen_def.generate_grounded_definition(model, tokenizer, device, keyword, evidence_rows)
    print(f"[{time.strftime('%H:%M:%S')}] {keyword}: definition generated ({time.time() - generation_start:.1f}s)")

    generation_path = os.path.join(entry_dir, f"generation_{keyword}.json")
    serialized = [gen_def.serialize_result("phi-3.5-mini", keyword, "intermediate", result)]
    with open(generation_path, "w") as f:
        json.dump(serialized, f, indent=2)

    parsed = result["parsed"]

    if parsed is not None and not result["keyword_verified"]:
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: WARNING, keyword still missing from definition after {result['retries_used']} retry.")

    entry = {
        "keyword": keyword,
        "definition": parsed.definition if parsed else None,
        "context_level_used": "intermediate",
        "keyword_verified": result["keyword_verified"],
        "children": parsed.technical_keywords[:MAX_CHILDREN] if parsed else [],
    }
    with open(word_bank_definition_path(keyword), "w") as f:
        json.dump(entry, f, indent=2)

    print(f"[{time.strftime('%H:%M:%S')}] {keyword}: done, total {time.time() - keyword_start:.1f}s")
    return entry


def get_or_build_word_bank_entry(keyword, model, tokenizer, device):
    """Return a keyword's word bank entry, building it if not already present.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    dict or None
    """
    if word_bank_entry_exists(keyword):
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: already in word bank, reused")
        return load_word_bank_entry(keyword)

    return process_keyword_into_word_bank(keyword, model, tokenizer, device)


def build_context_tree(root_keyword, model, tokenizer, device):
    """Build a context tree rooted at `root_keyword` via BFS.

    Every dequeued keyword is looked up or built in the word bank. A
    keyword already visited within this tree is still added as a node
    where it recurs, but is not expanded again. The tree is only
    returned once the entire BFS completes, nothing is written to disk
    mid-build, so a node's definition is never shown before its own
    processing (and its siblings') has actually finished.

    Parameters
    ----------
    root_keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    dict
        Root node: keyword, depth, definition, children (nested, same shape).
    """
    root_node = {"keyword": root_keyword, "depth": 1, "children": []}
    visited = {root_keyword}
    queue = deque([root_node])

    while queue:
        node = queue.popleft()
        entry = get_or_build_word_bank_entry(node["keyword"], model, tokenizer, device)

        if entry is None:
            node["status"] = "failed"
        elif node["depth"] < DEPTH_CAP:
            for child_keyword in entry["children"]:
                is_duplicate = child_keyword in visited
                child_node = {
                    "keyword": child_keyword,
                    "depth": node["depth"] + 1,
                    "children": [],
                    "duplicate": is_duplicate,
                }
                node["children"].append(child_node)
                if not is_duplicate:
                    visited.add(child_keyword)
                    queue.append(child_node)

    fill_definitions(root_node)
    return root_node


def fill_definitions(node):
    """Recursively attach each node's definition from the word bank.

    Run once after build_context_tree's BFS fully completes, so every
    node, including a duplicate whose keyword was processed elsewhere
    in the same tree, has its definition available by the time this runs.

    Parameters
    ----------
    node : dict
        Modified in place.
    """
    if word_bank_entry_exists(node["keyword"]):
        node["definition"] = load_word_bank_entry(node["keyword"])["definition"]
    else:
        node["definition"] = None
        node.setdefault("status", "failed")

    for child in node["children"]:
        fill_definitions(child)


def main():
    """Build a context tree for every keyword in ROOT_KEYWORDS, loading
    the generation model once and reusing it across all of them."""
    run_start = time.time()
    device = gen_def.get_device()

    model, tokenizer = gen_def.load_model_and_tokenizer(device)

    try:
        for root_keyword in ROOT_KEYWORDS:
            print(f"[{time.strftime('%H:%M:%S')}] building context tree: '{root_keyword}'")
            tree_start = time.time()
            tree = build_context_tree(root_keyword, model, tokenizer, device)

            out_dir = os.path.join(CONTEXT_TREES_DIR, root_keyword)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "tree.json")
            with open(out_path, "w") as f:
                json.dump(tree, f, indent=2)
            print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}' saved to {out_path}, total {time.time() - tree_start:.1f}s")
    finally:
        gen_def.unload_model(model, device)
        print(f"[{time.strftime('%H:%M:%S')}] model unloaded, whole run total {time.time() - run_start:.1f}s")


if __name__ == "__main__":
    main()