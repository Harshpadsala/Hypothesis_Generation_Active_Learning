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

The trees to build are read from ROOT_KEYWORDS_FILE (diseases.txt, one
keyword per line); edit ROOT_KEYWORDS_FILE or ROOT_KEYWORDS below to change them.

Author: Harsh Padsala
Updated: 2026-10-15 (log output reduced to timestamped one line messages with
the seconds of each step; banners and "Saved" or "Updated" lines removed)
Updated: 2026-10-16 (keyword log: one CSV row per keyword that was processed,
see append_keyword_log)
Updated: 2026-10-16 (tree log: one CSV row per saved tree, see append_tree_log;
both logs use the date format month/day/year hour:minute:second)
Updated: 2026-10-17 (DEPTH_CAP lowered from 4 to 3)
Updated: 2026-10-17 (root keywords read from diseases.txt; existing trees are
skipped; a failing root is reported and skipped, see main)
Updated: 2026-11-01 (search_forms_for: a keyword with "_" is searched as its
phrase with spaces, a keyword with brackets as itself and without brackets,
doc_ids merged; folders, files and tree nodes keep the keyword as written;
definition.json gets search_forms and search_phrase fields; a keyword with "/" is
logged and skipped, see process_keyword_into_word_bank; nodes without a
definition are removed from the tree and a root without one gets no tree.json)
"""

import os
import re
import csv
import json
import time
import traceback
from collections import deque

import pandas as pd

import build_cluster_representatives as build_reps
import add_context_windows as add_ctx
import generate_grounded_definitions as gen_def

WORD_BANK_DIR = "word_bank"

# CHANGE (2026-10-16): one row is appended per keyword that was actually
# processed (not for keywords reused from the word bank), across all runs and
# trees, so the file survives tmux sessions and can be opened in Excel or pandas.
LOG_TIME_FORMAT = "%m/%d/%Y %H:%M:%S"  # for example 10/16/2026 20:10:10, used by both log files
KEYWORD_LOG_PATH = os.path.join("logs", "keyword_log.csv")

# One row per context tree that was built and saved, in the same logs folder.
TREE_LOG_PATH = os.path.join("logs", "tree_log.csv")
TREE_LOG_COLUMNS = ["root_keyword", "timestamp", "generation_seconds"]
KEYWORD_LOG_COLUMNS = [
    "timestamp", "root_keyword", "keyword", "definition_seconds", "retries", "is_fail", "fail_reason",
]
CONTEXT_TREES_DIR = "context_trees"

# Root keywords to build trees for. Edit this list to change what gets
# run, no command-line arguments needed.
# CHANGE (2026-10-17): the roots are now read from a text file, one keyword
# per line (blank lines and repeated keywords are ignored). To run a short
# list by hand instead, set ROOT_KEYWORDS_FILE = None and fill ROOT_KEYWORDS.
ROOT_KEYWORDS_FILE = "diseases.txt"
# ROOT_KEYWORDS_FILE = "prep_drugs.txt"
ROOT_KEYWORDS = ["covid"]
# ROOT_KEYWORDS = ["endometriosis","covid","ketamine","iodine","covid","hypertension"]

# Maximum number of technical_keywords that become child nodes per keyword.
MAX_CHILDREN = 5

# Tree depth cap. Root is depth 1; a node at DEPTH_CAP is still
# grounded and given a definition, but is not expanded further.
DEPTH_CAP = 3  # CHANGE (2026-10-17): was 4


def search_forms_for(keyword):
    """Return the forms a keyword is searched as, and the form given to the model.

    CHANGE (2026-11-01):
    - "_" becomes a space: protamine_sulfate -> "protamine sulfate"
      (abstracts never contain the "_" form).
    - A keyword with brackets is searched both as written and without
      brackets: (ABCD1) -> "(ABCD1)" and "ABCD1"; their doc_ids are merged.
    - The model (and the keyword-in-definition check) gets the form without
      brackets only when the whole keyword is wrapped in brackets, e.g.
      "ABCD1" for (ABCD1); otherwise the form with brackets, e.g.
      "(r)-atenolol", because "r-atenolol" would be wrong.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    tuple[list[str], str]
        (search_forms, search_phrase)
    """
    phrase = keyword.replace("_", " ")
    bare = re.sub(r"[()\[\]{}]", "", phrase).strip(" -")
    search_forms = list(dict.fromkeys(form for form in [phrase, bare] if form))
    wrapped = re.fullmatch(r"[(\[{].*[)\]}]", phrase) is not None
    search_phrase = bare if wrapped and bare else phrase
    return search_forms, search_phrase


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


def append_keyword_log(root_keyword, keyword, definition_seconds, retries, fail_reason):
    """Append one row to KEYWORD_LOG_PATH (creating the file with its header
    on first use). is_fail is true exactly when fail_reason is not empty.

    A problem writing the log is printed and never stops the pipeline.

    Parameters
    ----------
    root_keyword : str
        The tree being built, so rows from different trees can be told apart.
    keyword : str
    definition_seconds : float
        Model generation time with all attempts (retries) added together.
        0 when no generation happened (no documents found).
    retries : int
    fail_reason : str
        Empty string if a definition was produced.
    """
    try:
        os.makedirs(os.path.dirname(KEYWORD_LOG_PATH), exist_ok=True)
        is_new_file = not os.path.exists(KEYWORD_LOG_PATH)
        with open(KEYWORD_LOG_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new_file:
                writer.writerow(KEYWORD_LOG_COLUMNS)
            writer.writerow([
                time.strftime(LOG_TIME_FORMAT), root_keyword, keyword,
                f"{definition_seconds:.1f}", retries, bool(fail_reason), fail_reason,
            ])
    except Exception as error:
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: could not write the keyword log: {error}")


def append_tree_log(root_keyword, generation_seconds):
    """Append one row to TREE_LOG_PATH (header written on first use): the
    root keyword, the finish time, and the seconds from the start of the
    tree build to the saved tree.json. A problem writing the log is printed
    and never stops the pipeline.

    Parameters
    ----------
    root_keyword : str
    generation_seconds : float
    """
    try:
        os.makedirs(os.path.dirname(TREE_LOG_PATH), exist_ok=True)
        is_new_file = not os.path.exists(TREE_LOG_PATH)
        with open(TREE_LOG_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new_file:
                writer.writerow(TREE_LOG_COLUMNS)
            writer.writerow([root_keyword, time.strftime(LOG_TIME_FORMAT), f"{generation_seconds:.1f}"])
    except Exception as error:
        print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}': could not write the tree log: {error}")


def process_keyword_into_word_bank(keyword, model, tokenizer, device, root_keyword=""):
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
    root_keyword : str
        Tree being built, only used for the keyword log.

    Returns
    -------
    dict or None
        The structured word bank entry (same shape as
        load_word_bank_entry). None if no matches or no English
        abstracts were found for `keyword`, no entry is written in
        that case.
    """
    keyword_start = time.time()

    # CHANGE (2026-11-01): the keyword is used as a folder and file name, and
    # "/" made nested folders (ERK1/2 -> word_bank/ERK1/2/), so saving
    # clusters_ERK1/2.csv crashed and the whole tree was lost. Such keywords
    # are logged and skipped, before any folder is created.
    if "/" in keyword:
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: skipped, '/' in keyword")
        append_keyword_log(root_keyword, keyword, 0.0, 0, "skipped: '/' in keyword")
        return None

    entry_dir = word_bank_dir_for(keyword)
    os.makedirs(entry_dir, exist_ok=True)

    # CHANGE (2026-11-01): searched, given context and defined by its search
    # forms (see search_forms_for); folder and file names keep the keyword.
    search_forms, phrase = search_forms_for(keyword)

    representatives_df = build_reps.build_representatives_csv(keyword, output_dir=entry_dir, search_forms=search_forms)
    if representatives_df is None:
        append_keyword_log(root_keyword, keyword, 0.0, 0, build_reps.NO_RESULT["reason"] or "no result")
        return None

    add_ctx.add_context_windows_to_csv(keyword, cluster_dir=entry_dir, search_forms=search_forms)
    csv_path = os.path.join(entry_dir, f"clusters_{keyword}.csv")
    representatives_df = pd.read_csv(csv_path)

    evidence_rows = list(zip(representatives_df["doc_id"], representatives_df["intermediate_context"].fillna("")))
    generation_start = time.time()
    result = gen_def.generate_grounded_definition(model, tokenizer, device, phrase, evidence_rows)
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
        "search_phrase": phrase,  # CHANGE (2026-11-01): given to the model
        "search_forms": search_forms,  # CHANGE (2026-11-01): searched, doc_ids merged
        "definition": parsed.definition if parsed else None,
        "context_level_used": "intermediate",
        "keyword_verified": result["keyword_verified"],
        "children": parsed.technical_keywords[:MAX_CHILDREN] if parsed else [],
    }
    with open(word_bank_definition_path(keyword), "w") as f:
        json.dump(entry, f, indent=2)

    fail_reason = ""
    if parsed is None:
        if str(result["parse_error"]).startswith("OOM"):
            fail_reason = "GPU out of memory"
        elif str(result["parse_error"]).startswith("No JSON object"):
            fail_reason = "no JSON in the response"
        else:
            fail_reason = "response did not match the schema"
    append_keyword_log(root_keyword, keyword, result["total_generation_seconds"], result["retries_used"], fail_reason)

    print(f"[{time.strftime('%H:%M:%S')}] {keyword}: done, total {time.time() - keyword_start:.1f}s")
    return entry


def get_or_build_word_bank_entry(keyword, model, tokenizer, device, root_keyword=""):
    """Return a keyword's word bank entry, building it if not already present.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str
    root_keyword : str
        Tree being built, only used for the keyword log.

    Returns
    -------
    dict or None
    """
    if word_bank_entry_exists(keyword):
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: already in word bank, reused")
        return load_word_bank_entry(keyword)

    return process_keyword_into_word_bank(keyword, model, tokenizer, device, root_keyword)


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
        entry = get_or_build_word_bank_entry(node["keyword"], model, tokenizer, device, root_keyword)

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
    remove_undefined_children(root_node)  # CHANGE (2026-11-01)
    return root_node


def remove_undefined_children(node):
    """Recursively remove every child node that has no definition.

    CHANGE (2026-11-01): failed nodes (no documents found, skipped, model
    output that could not be parsed) used to stay in tree.json with
    definition null and status failed. They are now left out; why each
    one failed is still in the keyword log. A root with no definition is
    handled in main (no tree.json is saved).

    Parameters
    ----------
    node : dict
        Modified in place.
    """
    node["children"] = [child for child in node["children"] if child.get("definition")]
    for child in node["children"]:
        remove_undefined_children(child)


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


def load_root_keywords():
    """Return the root keywords to build trees for: the lines of
    ROOT_KEYWORDS_FILE when it is set, otherwise ROOT_KEYWORDS. Lines are
    stripped, blank lines are dropped, and a keyword that appears more than
    once is kept only at its first position.

    Returns
    -------
    list[str]
    """
    if ROOT_KEYWORDS_FILE is None:
        return list(ROOT_KEYWORDS)
    with open(ROOT_KEYWORDS_FILE) as f:
        lines = [line.strip() for line in f]
    return list(dict.fromkeys(line for line in lines if line))


def main():
    """Build a context tree for every root keyword (see load_root_keywords),
    loading the generation model once and reusing it across all of them.

    A root whose tree.json already exists is skipped, so a restarted run
    continues with the first unfinished root. A root that fails with an
    unexpected error is reported and skipped, and the run carries on with
    the next one; it has no tree.json, so a later run tries it again.
    CHANGE (2026-11-01): a root that gets no definition is not saved
    either (no tree.json), so a later run also tries it again; why it
    failed is in the keyword log."""
    run_start = time.time()
    root_keywords = load_root_keywords()
    n_built = n_skipped = n_failed = n_undefined = 0
    device = gen_def.get_device()

    model, tokenizer = gen_def.load_model_and_tokenizer(device)

    try:
        for position, root_keyword in enumerate(root_keywords, start=1):
            out_dir = os.path.join(CONTEXT_TREES_DIR, root_keyword)
            out_path = os.path.join(out_dir, "tree.json")
            if os.path.exists(out_path):
                print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}' already exists ({position} of {len(root_keywords)}), skipped")
                n_skipped += 1
                continue

            print(f"[{time.strftime('%H:%M:%S')}] building context tree: '{root_keyword}' ({position} of {len(root_keywords)})")
            tree_start = time.time()
            try:
                tree = build_context_tree(root_keyword, model, tokenizer, device)
                if not tree.get("definition"):  # CHANGE (2026-11-01): root without a definition is not saved
                    n_undefined += 1
                    print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}': root has no definition, no tree.json saved")
                    continue
                os.makedirs(out_dir, exist_ok=True)
                with open(out_path, "w") as f:
                    json.dump(tree, f, indent=2)
            except Exception:
                n_failed += 1
                print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}' FAILED, skipping it and continuing:")
                print(traceback.format_exc())
                continue
            n_built += 1
            print(f"[{time.strftime('%H:%M:%S')}] tree '{root_keyword}' saved to {out_path}, total {time.time() - tree_start:.1f}s")
            append_tree_log(root_keyword, time.time() - tree_start)
    finally:
        gen_def.unload_model(model, device)
        print(
            f"[{time.strftime('%H:%M:%S')}] model unloaded, whole run total {time.time() - run_start:.1f}s "
            f"({n_built} trees built, {n_skipped} skipped, {n_failed} failed, {n_undefined} roots without a definition)"
        )


if __name__ == "__main__":
    main()