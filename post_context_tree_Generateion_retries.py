"""
post_context_tree_Generateion_retries.py

Post-processing after the context trees are built: every keyword whose
definition is missing, or does not contain the keyword itself, gets a new
definition from a strict few-shot retry, and the trees that use it are
rebuilt.

The embedding of a keyword is taken at the keyword's first occurrence in
its definition, so a definition without the keyword gives no embedding.
"Contains the keyword" means any of the pipeline's search forms
(build_context_tree.search_forms_for: "_" as a space, brackets as written
and bare) appears anywhere in the definition, ignoring case. Anything may
come right before or after it ("DAA" is found in "(DAAs)").

Steps (all run in order by default):
    find     the affected keywords:
             - "keyword not in definition": a node of a context tree whose
               definition does not contain its keyword;
             - "no definition": a word bank entry with evidence (a clusters
               file) but no definition, i.e. the model output could not be
               parsed. Such a keyword is left out of every tree.
             - "definition moved": a clusters file but no definition.json, i.e.
               moved by cleanup in a run that stopped before its retry.
             Keywords with no documents found have no evidence and are not
             retried. Also finds the trees to rebuild: every tree with an
             affected keyword as a node, or as a listed child of one of its
             nodes. Saved to logs/post_context_tree_retries/<time>_affected.csv
             and <time>_trees.csv.
    cleanup  moves the definition.json and generation_<keyword>.json of each
             affected keyword, and each tree to rebuild, to
             cleanup/removed_<date>/ (log in cleanup/logs/). Nothing is
             deleted. The clusters file stays: it is the evidence.
    retry    a new definition for each affected keyword from its saved
             evidence: the pipeline's system prompt and evidence prompt,
             with working definitions as few-shot examples. If the keyword
             is missing (or the output does not parse), retry up to
             MAX_RETRIES times at RETRY_TEMPERATURE with a strict block
             (abbreviations written verbatim, the keyword demanded word for
             word, the wrong start named). The failed definition is not
             quoted back: the model copied it. Written in the pipeline's
             format, plus "fix": "post context tree few-shot retry".
    trees    build_context_tree.main for each root file. Existing trees are
             skipped, so only the moved trees (and roots that never had a
             tree) are built. Word bank entries are reused. Every new
             definition made during the rebuild goes through the normal
             pipeline first and gets the same few-shot retry if its keyword
             is missing.
    check    every node of every tree: is its keyword in its definition?
             <time>_results.csv (one row per affected keyword, old and new
             definition) and <time>_missing_after.csv (nodes still without
             their keyword).

A stopped run continues when run again: keywords whose definition was moved
but not yet retried are found as "definition moved", and moved trees have no
tree.json, so they are built.

Run (GPU, research311 environment):

    python -u post_context_tree_Generateion_retries.py
    nohup python -u post_context_tree_Generateion_retries.py > logs/post_context_tree_retries.out 2>&1 &

The pipeline files are not changed; the few-shot retry lives in this script.
Written from failure_fixes/07_keyword_missing_rerun.py (the 2026-11-12 run:
236 of 237 keywords fixed). Differences: the affected keywords are found
from the context trees, the few-shot examples are fixed text, and only the
trees that use an affected keyword are rebuilt.

Author: Harsh Padsala
Date: 2026-11-13
"""

import datetime
import json
import os
import shutil
import sys
import time

STAGE2_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(STAGE2_DIR)  # pipeline paths are relative to Stage2
sys.path.insert(0, STAGE2_DIR)

import pandas as pd

import build_context_tree as bct
import generate_grounded_definitions as gen_def

MAX_RETRIES = 5  # retries per keyword after the first attempt
RETRY_TEMPERATURE = 0.7  # retries sample more freely so they do not repeat the failed definition
# Few-shot examples: working word bank definitions (2026-11-12). Fixed text, so they do not change with the word bank.
FEW_SHOT_EXAMPLES = (
    "keyword: levodopa\n"
    "definition: Levodopa is a medication used in the treatment of Parkinson's disease, often in combination with "
    "carbidopa, to increase dopamine release and manage motor symptoms.\n\n"
    "keyword: asthma\n"
    "definition: Asthma is a chronic disease characterized by the narrowing of air passages in the lungs due to "
    "inflammation and muscle tightening.\n\n"
    "keyword: inflammation\n"
    "definition: Inflammation is a biological response to injury or infection, characterized by increased blood flow, "
    "capillary permeability, and leukocyte infiltration, often resulting in redness, swelling, heat, and pain.\n\n"
    "keyword: NSAID\n"
    "definition: NSAID is a non-steroidal anti-inflammatory drug with analgesic, antipyretic, and anti-inflammatory "
    "properties.\n\n"
    "keyword: biopsy\n"
    "definition: Biopsy is a procedure involving the extraction of cells or tissues for examination to diagnose disease."
)
# Strict retry block examples: abbreviations written verbatim.
STRICT_EXAMPLES = (
    "keyword: DHFR\n"
    "definition: DHFR is an enzyme that catalyzes the conversion of folic acid into tetrahydrofolate, playing a crucial "
    "role in cellular metabolism and a target for anticancer and antibiotic therapies.\n\n"
    "keyword: BPH\n"
    "definition: BPH is a common urological condition in aging men characterized by prostate growth causing urinary "
    "obstruction."
)
FEW_SHOT_BLOCK = ("Examples of correct definitions. Each one uses the exact keyword, as given, as the subject at the "
                  "start of the sentence:\n\n" + FEW_SHOT_EXAMPLES + "\n\nNow do the same for the keyword below.\n\n")
# A prompt just under 4,096 tokens is trimmed: output that crosses 4,096 tokens degenerates.
SWITCH_TOKENS, OUTPUT_ROOM = 4096, 600

ROOT_FILES = ["diseases.txt", "prep_drugs.txt"]
WORD_BANK_DIR = bct.WORD_BANK_DIR
CONTEXT_TREES_DIR = bct.CONTEXT_TREES_DIR
OUT_DIR = os.path.join("logs", "post_context_tree_retries")
CLEANUP_LOG_DIR = os.path.join("cleanup", "logs")
REMOVED_DIR = os.path.join("cleanup", f"removed_{datetime.date.today().isoformat()}")
STAMP = time.strftime("%Y-%m-%d_%H%M%S")
LOG_ROOT = "post_tree_retry"  # root_keyword column of logs/keyword_log.csv for the retry step


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def keyword_found(keyword, definition):
    """True if any search form of `keyword` is in `definition`, ignoring case."""
    if not isinstance(definition, str) or not definition.strip():
        return False
    forms, _ = bct.search_forms_for(keyword)
    return any(form and form.lower() in definition.lower() for form in forms)


def nodes(node):
    yield node
    for child in node.get("children", []):
        yield from nodes(child)


def tree_paths():
    for root in sorted(os.listdir(CONTEXT_TREES_DIR)):
        path = os.path.join(CONTEXT_TREES_DIR, root, "tree.json")
        if os.path.exists(path):
            yield root, path


def clusters_path(keyword):
    return os.path.join(WORD_BANK_DIR, keyword, f"clusters_{keyword}.csv")


def move_to_removed(path):
    """Move `path` to REMOVED_DIR/<same relative path>; a name already there gets a time suffix."""
    target = os.path.join(REMOVED_DIR, path)
    if os.path.exists(target):
        target = f"{target}__{STAMP}"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.move(path, target)
    return target


def load_roots():
    roots = set()
    for root_file in ROOT_FILES:
        with open(root_file) as f:
            roots |= {line.strip() for line in f if line.strip()}
    return roots


# Step: find

def find_affected():
    roots = load_roots()
    rows = {}
    for root, path in tree_paths():
        for node in nodes(read_json(path)):
            if node["keyword"] not in rows and not keyword_found(node["keyword"], node.get("definition")):
                rows[node["keyword"]] = {"keyword": node["keyword"], "problem": "keyword not in definition",
                                         "old_definition": node.get("definition")}
    for keyword in sorted(os.listdir(WORD_BANK_DIR)):
        path = bct.word_bank_definition_path(keyword)
        if keyword in rows or not os.path.isfile(path) or not os.path.exists(clusters_path(keyword)):
            continue
        definition = read_json(path).get("definition")
        if not (isinstance(definition, str) and definition.strip()):
            rows[keyword] = {"keyword": keyword, "problem": "no definition", "old_definition": definition}
    for keyword in sorted(os.listdir(WORD_BANK_DIR)):
        if (keyword not in rows and os.path.exists(clusters_path(keyword))
                and not os.path.exists(bct.word_bank_definition_path(keyword))):
            rows[keyword] = {"keyword": keyword, "problem": "definition moved", "old_definition": None}

    affected = pd.DataFrame(list(rows.values()), columns=["keyword", "problem", "old_definition"])
    affected.insert(1, "is_root", affected["keyword"].isin(roots))
    affected.insert(3, "has_evidence", affected["keyword"].map(lambda k: os.path.exists(clusters_path(k))))

    # trees to rebuild: an affected keyword is a node, or a listed child of a node that is expanded
    affected_set = set(affected["keyword"])
    trees = []
    for root, path in tree_paths():
        for node in nodes(read_json(path)):
            listed = []
            if node.get("depth", bct.DEPTH_CAP) < bct.DEPTH_CAP and bct.word_bank_entry_exists(node["keyword"]):
                listed = bct.load_word_bank_entry(node["keyword"]).get("children", [])
            hits = sorted(affected_set & ({node["keyword"]} | set(listed)))
            if hits:
                trees.append({"root": root, "affected_keyword": hits[0]})
                break
    trees = pd.DataFrame(trees, columns=["root", "affected_keyword"])

    os.makedirs(OUT_DIR, exist_ok=True)
    affected.to_csv(os.path.join(OUT_DIR, f"{STAMP}_affected.csv"), index=False)
    trees.to_csv(os.path.join(OUT_DIR, f"{STAMP}_trees.csv"), index=False)
    log(f"find: saved {STAMP}_affected.csv and {STAMP}_trees.csv in {OUT_DIR}")
    return affected, trees


# Step: cleanup

def cleanup(affected, trees):
    moves = []
    for keyword in affected["keyword"]:
        for file_name in ["definition.json", f"generation_{keyword}.json"]:
            moves.append(("word bank", keyword, os.path.join(WORD_BANK_DIR, keyword, file_name)))
    moves += [("context tree", root, os.path.join(CONTEXT_TREES_DIR, root)) for root in trees["root"]]

    rows = []
    for kind, name, path in moves:
        if not os.path.exists(path):
            continue  # moved in an earlier run
        rows.append({"kind": kind, "name": name, "path": path, "moved_to": move_to_removed(path)})
    moved = pd.DataFrame(rows, columns=["kind", "name", "path", "moved_to"])
    os.makedirs(CLEANUP_LOG_DIR, exist_ok=True)
    log_path = os.path.join(CLEANUP_LOG_DIR, f"{STAMP}_post_context_tree_retries.csv")
    moved.to_csv(log_path, index=False)
    counts = moved.groupby("kind").size().to_dict() if len(moved) else {}
    log(f"cleanup: moved {counts} to {REMOVED_DIR}; log: {log_path}")


# Few-shot generation

def few_shot_prompt(phrase, evidence, previous_definition=None):
    """The pipeline's evidence prompt after the few-shot examples. A retry adds
    a strict block (as in stage 1, generate_baseline_2_reponse.py): examples
    where an abbreviation appears verbatim, then the demand that the keyword
    appear word for word, naming the wrong start."""
    reminder = (f'\n\nAs in the examples, the definition must start with the exact keyword "{phrase}" as its subject '
                f'("{phrase} is ..." or "{phrase} refers to ..."). Copy the keyword letter by letter: "{phrase}". '
                f'If it is an abbreviation, write it first and the full name after it in brackets, e.g. '
                f'"{phrase} (full name) is ...". Do not start with "A", "An", "To" or the full name.')
    if previous_definition is not None:
        wrong_start = " ".join(previous_definition.split()[:4])
        reminder += (f'\n\nSTRICT RETRY: your previous definition started with "{wrong_start}" and did not contain '
                     f'the keyword "{phrase}". Here are examples of correct definitions where the exact keyword appears '
                     f'verbatim:\n\n{STRICT_EXAMPLES}\n\n'
                     f'Now define the keyword "{phrase}" using the EXACT keyword verbatim. The keyword "{phrase}" MUST '
                     f'appear word for word in the definition. Start the definition directly with "{phrase}". Do NOT '
                     f'define any other word, base form, full name or spelling instead of it.')
    return FEW_SHOT_BLOCK + gen_def.build_user_prompt(phrase, evidence) + reminder


def prompt_tokens(tokenizer, user_prompt):
    messages = [{"role": "system", "content": gen_def.SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    return len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)["input_ids"])


def few_shot_generate(model, tokenizer, device, phrase, evidence_rows):
    """Few-shot generation with up to MAX_RETRIES retries until the definition
    contains `phrase`. Returns a result shaped like
    gen_def.generate_grounded_definition's, plus "attempts" (every attempt)
    and "evidence_rows_used". Kept: the first attempt with the keyword, else
    the last one that parsed, else the last attempt."""
    evidence = [(doc_id, gen_def.cap_evidence_text(text, phrase)) for doc_id, text in evidence_rows]
    n_tokens = prompt_tokens(tokenizer, few_shot_prompt(phrase, evidence))
    if SWITCH_TOKENS - OUTPUT_ROOM < n_tokens <= SWITCH_TOKENS:
        while len(evidence) > 1 and prompt_tokens(tokenizer, few_shot_prompt(phrase, evidence)) > SWITCH_TOKENS - OUTPUT_ROOM:
            evidence = evidence[:-1]
        log(f"{phrase}: prompt was {n_tokens:,} tokens, evidence cut to {len(evidence)} rows")

    attempts, kept, previous, seconds = [], None, None, 0.0
    for attempt in range(1 + MAX_RETRIES):
        args = gen_def.GENERATION_ARGS if attempt == 0 else {**gen_def.RETRY_GENERATION_ARGS, "temperature": RETRY_TEMPERATURE}
        result = gen_def._run_one_generation_attempt(model, tokenizer, device, few_shot_prompt(phrase, evidence, previous), args)
        seconds += result["generation_seconds"] or 0.0
        definition = result["parsed"].definition if result["parsed"] else None
        result["keyword_verified"] = keyword_found(phrase, definition)
        result["retries_used"] = attempt
        attempts.append(result)
        if result["parsed"] is not None:
            kept, previous = result, definition
        if result["keyword_verified"]:
            break
        reason = "no keyword" if definition else f"did not parse ({str(result['parse_error'])[:60]})"
        log(f"{phrase}: few-shot attempt {attempt + 1} of {1 + MAX_RETRIES}, {reason}: {str(definition)[:90]!r}")

    kept = dict(kept or attempts[-1])
    if kept["parsed"] is not None:  # same cleanup as generate_grounded_definition
        kept["parsed"] = kept["parsed"].model_copy(update={
            "technical_keywords": gen_def.clean_technical_keywords(kept["parsed"].technical_keywords, phrase),
            "supporting_claims": kept["parsed"].supporting_claims[:15]})
    kept.update(retries_used=len(attempts) - 1, total_generation_seconds=seconds,
                attempts=attempts, evidence_rows_used=len(evidence))
    return kept


# Step: retry

def has_good_definition(keyword):
    path = bct.word_bank_definition_path(keyword)
    return os.path.exists(path) and keyword_found(keyword, read_json(path).get("definition"))


def retry(affected):
    # a keyword still missing from an earlier run's new definition is tried again
    todo = [k for k in affected["keyword"] if not has_good_definition(k)]
    no_evidence = [k for k in todo if not os.path.exists(clusters_path(k))]
    todo = [k for k in todo if k not in no_evidence]
    log(f"retry: {len(todo)} keywords to define; {len(affected) - len(todo) - len(no_evidence)} already done; "
        f"{len(no_evidence)} without a clusters file are left to the tree rebuild: {no_evidence}")
    if not todo:
        return

    device = gen_def.get_device()
    model, tokenizer = gen_def.load_model_and_tokenizer(device)
    start = time.time()
    try:
        for i, keyword in enumerate(todo, start=1):
            search_forms, phrase = bct.search_forms_for(keyword)
            clusters = pd.read_csv(clusters_path(keyword))
            evidence_rows = list(zip(clusters["doc_id"], clusters["intermediate_context"].fillna("")))
            result = few_shot_generate(model, tokenizer, device, phrase, evidence_rows)
            parsed = result["parsed"]

            folder = os.path.join(WORD_BANK_DIR, keyword)
            with open(os.path.join(folder, f"generation_{keyword}.json"), "w") as f:
                json.dump([gen_def.serialize_result("phi-3.5-mini", keyword, "intermediate", a) for a in result["attempts"]], f, indent=2)
            entry = {"keyword": keyword, "search_phrase": phrase, "search_forms": search_forms,
                     "definition": parsed.definition if parsed else None, "context_level_used": "intermediate",
                     "keyword_verified": result["keyword_verified"],
                     "children": parsed.technical_keywords[:bct.MAX_CHILDREN] if parsed else [],
                     "fix": "post context tree few-shot retry"}
            with open(bct.word_bank_definition_path(keyword), "w") as f:
                json.dump(entry, f, indent=2)
            bct.append_keyword_log(LOG_ROOT, keyword, result["total_generation_seconds"], result["retries_used"],
                                   "" if parsed else "no definition after few-shot retries")
            status = "found" if result["keyword_verified"] else ("STILL MISSING" if parsed else "NO DEFINITION")
            log(f"retry: {i} of {len(todo)} {keyword}: {status} after {len(result['attempts'])} attempts, "
                f"{(time.time() - start) / 60:.1f} min")
    finally:
        gen_def.unload_model(model, device)


# Step: trees

def rebuild_trees():
    original = gen_def.generate_grounded_definition

    def generate_with_few_shot_retry(model, tokenizer, device, keyword, evidence_rows):
        result = original(model, tokenizer, device, keyword, evidence_rows)
        definition = result["parsed"].definition if result["parsed"] else None
        if keyword_found(keyword, definition):
            return result
        log(f"{keyword}: keyword missing after the normal pipeline, few-shot retry")
        few_shot = few_shot_generate(model, tokenizer, device, keyword, evidence_rows)
        few_shot["retries_used"] += result["retries_used"] + 1
        few_shot["total_generation_seconds"] += result["total_generation_seconds"]
        return few_shot

    gen_def.generate_grounded_definition = generate_with_few_shot_retry  # build_context_tree calls it through gen_def
    start = time.time()
    try:
        for root_file in ROOT_FILES:
            log(f"trees: {root_file}")
            bct.ROOT_KEYWORDS_FILE = root_file
            bct.main()
    finally:
        gen_def.generate_grounded_definition = original
    log(f"trees: rebuild took {(time.time() - start) / 3600:.1f} h")


# Step: check

def check(affected):
    rows = []
    for _, r in affected.iterrows():
        path = bct.word_bank_definition_path(r["keyword"])
        entry = read_json(path) if os.path.exists(path) else {}
        generation_path = os.path.join(WORD_BANK_DIR, r["keyword"], f"generation_{r['keyword']}.json")
        rows.append({"keyword": r["keyword"], "is_root": r["is_root"], "problem": r["problem"],
                     "found_now": keyword_found(r["keyword"], entry.get("definition")),
                     "attempts": len(read_json(generation_path)) if os.path.exists(generation_path) else 0,
                     "children": len(entry.get("children", [])),
                     "old_definition": r["old_definition"], "new_definition": entry.get("definition")})
    results = pd.DataFrame(rows, columns=["keyword", "is_root", "problem", "found_now", "attempts", "children",
                                          "old_definition", "new_definition"])
    results_path = os.path.join(OUT_DIR, f"{STAMP}_results.csv")
    results.to_csv(results_path, index=False)
    log(f"check: keyword in definition now for {results['found_now'].sum()} of {len(results)} affected keywords; "
        f"no definition: {results['new_definition'].isna().sum()}; saved {results_path}")

    rows, n_trees, n_nodes = [], 0, 0
    for root, path in tree_paths():
        n_trees += 1
        for node in nodes(read_json(path)):
            n_nodes += 1
            if not keyword_found(node["keyword"], node.get("definition")):
                rows.append({"root": root, "keyword": node["keyword"], "depth": node.get("depth"),
                             "definition": node.get("definition")})
    missing = pd.DataFrame(rows, columns=["root", "keyword", "depth", "definition"])
    missing_path = os.path.join(OUT_DIR, f"{STAMP}_missing_after.csv")
    missing.to_csv(missing_path, index=False)
    n_roots = len(load_roots())
    log(f"check: {n_trees} trees for {n_roots} roots, {n_nodes} nodes; nodes without their keyword: {len(missing)} "
        f"({missing['keyword'].nunique()} keywords); saved {missing_path}")


def main():
    log(f"working folder: {os.getcwd()} | MAX_RETRIES: {MAX_RETRIES}")
    affected, trees = find_affected()
    counts = affected.groupby(["problem", "is_root"]).size().unstack("is_root", fill_value=0) if len(affected) else "none"
    log(f"{len(affected)} affected keywords, {len(trees)} trees to rebuild\n{counts}")
    if len(affected) == 0:
        log("nothing to do")
        return
    cleanup(affected, trees)
    retry(affected)
    rebuild_trees()
    check(affected)
    log("done")


if __name__ == "__main__":
    main()
