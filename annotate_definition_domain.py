"""
annotate_definition_domain.py

Labels the current definition of every non-root word bank keyword as
strictly_medical or generic, with Qwen2.5-7B-Instruct as the judge. Step 1
of the medical definition fix: the keywords labelled generic are the ones
whose definition will later be regenerated with a strict medical prompt
(a separate script). Nothing in the word bank or the trees is changed.

Keywords:
    Every keyword in word_bank/ with a non-empty definition.json that is
    not a root keyword (diseases.txt, prep_drugs.txt; both only read).

Labels (judged from the definition text only, not from what the model
knows about the word):
    strictly_medical  the whole definition is about medicine, clinical
                      care, disease, drugs, or the biology of living
                      organisms.
    generic           an everyday or non-biomedical sense (engineering,
                      computing, physics, materials, business, law, ...),
                      a biomedical sense mixed with any non-biomedical
                      example or application, or too vague to name a
                      biomedical sense.
    unparsed          the model's answer had no valid label (raw_output
                      keeps it).

The prompt is a system prompt with the rules plus FEW_SHOT_EXAMPLES as
earlier chat turns, then the keyword and its definition. The answer is a
JSON object {"label", "reason"}; decoding is greedy, so a rerun gives the
same labels.

Output: medical_definitions/definition_domain_labels.csv, one row per keyword:
    keyword, label, reason, n_tree_nodes, definition, raw_output
    n_tree_nodes: how many tree nodes (depth 2 or 3) use the keyword.
The CSV is written after every batch. Keywords already in it are skipped,
so a stopped run continues where it stopped (delete the CSV to label
everything again).

Run directly (GPU, research311 environment):

    python annotate_definition_domain.py

Author: Harsh Padsala
Date: 2026-11-22
"""

import collections
import json
import os
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_context_tree import CONTEXT_TREES_DIR, WORD_BANK_DIR

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
ROOT_FILES = ["diseases.txt", "prep_drugs.txt"]
OUTPUT_DIR = "medical_definitions"
LABELS_PATH = os.path.join(OUTPUT_DIR, "definition_domain_labels.csv")
LABELS = ["strictly_medical", "generic"]
BATCH_SIZE = 16  # 32 peaked at 21.3 of 24 GB in the test, too close for the longest definitions
MAX_NEW_TOKENS = 80

SYSTEM_PROMPT = """You judge whether the definition of a keyword is strictly about its medical or biomedical sense.

Answer strictly_medical when the whole definition is about medicine, clinical care, disease, drugs or pharmacology, or the biology of living organisms (physiology, biochemistry, molecular and cell biology, microbiology, genetics, immunology).

Answer generic when any of these is true:
- the definition describes an everyday, general or non-biomedical sense (engineering, computing, communication, physics, materials, chemistry outside living organisms, business, law, social science, and so on);
- the definition mixes a biomedical sense with any non-biomedical example, application or field;
- the definition is too vague to identify a biomedical sense.

Judge only the definition text you are given, not what you know about the word: a medical word with a non-medical definition is generic.

Output ONLY a JSON object: {"label": "strictly_medical" or "generic", "reason": "at most 15 words"}. No text before or after it."""

FEW_SHOT_EXAMPLES = [
    ("hypertension",
     "Hypertension is a condition characterized by persistently elevated blood pressure, often associated with increased risk of cardiovascular diseases such as heart failure, stroke, and kidney disease.",
     "strictly_medical", "A clinical condition of blood pressure and cardiovascular disease."),
    ("pressure",
     "Pressure is a quantitative measure of the internal forces exerted by a fluid or gas on a surface, often leading to stress on structures or requiring adjustments in systems such as traffic flow, communication infrastructure, or sensor-based monitoring.",
     "generic", "Physical and engineering sense: structures, traffic flow, communication infrastructure."),
    ("receptor",
     "A receptor is a protein molecule that receives and responds to chemical signals from outside a cell, often by binding to specific molecules like hormones or neurotransmitters.",
     "strictly_medical", "A cell protein binding hormones and neurotransmitters; cell biology."),
    ("cells",
     "Cells are the basic structural, functional, and biological units of life, with properties such as electropermeabilization, involvement in photovoltaic cell function, and division patterns.",
     "generic", "Mixes biological cells with photovoltaic cells."),
    ("metabolism",
     "Metabolism refers to the biochemical processes that occur within a living organism to maintain life, including the chemical reactions that convert food and nutrients into energy and building blocks for growth, as well as the elimination of waste products.",
     "strictly_medical", "Biochemical processes of living organisms."),
    ("agent",
     "Agent acts as an intermediary or representative, often in legal, business, or governmental contexts, facilitating interactions or transactions between parties.",
     "generic", "Legal and business sense, not a biomedical agent."),
    ("acid",
     "Acid is a substance that can donate a proton (H+) in a chemical reaction, typically characterized by a pH less than 7, and is involved in processes such as the acid–base neutralization in a tank where the liquid level and pH are determined by the flow rate of acid and base.",
     "generic", "General chemistry in an industrial tank, not living organisms."),
    ("activity",
     "activity is an action or series of actions, often involving human or mechanical processes, aimed at achieving a specific goal or result.",
     "generic", "Everyday sense with no biomedical meaning."),
]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def user_turn(keyword, definition):
    return f"Keyword: {keyword}\nDefinition: {definition}"


def build_messages(keyword, definition):
    """Chat messages for one keyword: system rules, the few-shot examples
    as earlier turns, then the keyword's definition."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_keyword, example_definition, label, reason in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": user_turn(example_keyword, example_definition)})
        messages.append({"role": "assistant", "content": json.dumps({"label": label, "reason": reason})})
    messages.append({"role": "user", "content": user_turn(keyword, definition)})
    return messages


def parse_answer(text):
    """(label, reason) from the model's answer; label "unparsed" if no valid label."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            answer = json.loads(match.group(0))
            label = str(answer.get("label", "")).strip().lower()
            if label in LABELS:
                return label, str(answer.get("reason", "")).strip()
        except json.JSONDecodeError:
            pass
    found = [label for label in LABELS if label in text.lower()]
    if len(found) == 1:  # a single label word outside valid JSON
        return found[0], ""
    return "unparsed", ""


def label_batch(rows, model, tokenizer):
    """Labels for a batch of (keyword, definition) rows, in one generate call.

    Returns
    -------
    list[tuple[str, str, str]]
        (label, reason, raw answer) per row.
    """
    prompts = [tokenizer.apply_chat_template(build_messages(k, d), tokenize=False, add_generation_prompt=True)
               for k, d in rows]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return [(*parse_answer(a), a.strip()) for a in answers]


def tree_node_counts():
    """{keyword: number of tree nodes below the root that use it}."""
    counts = collections.Counter()

    def walk(node):
        yield node
        for child in node.get("children", []):
            yield from walk(child)

    for root in os.listdir(CONTEXT_TREES_DIR):
        path = os.path.join(CONTEXT_TREES_DIR, root, "tree.json")
        if os.path.exists(path):
            with open(path) as f:
                counts.update(n["keyword"] for n in walk(json.load(f)) if n["depth"] > 1)
    return counts


def load_non_root_definitions():
    """[(keyword, definition)] for every non-root word bank keyword with a definition, sorted."""
    roots = set()
    for root_file in ROOT_FILES:
        with open(root_file) as f:
            roots.update(line.strip() for line in f if line.strip())
    rows = []
    for keyword in sorted(os.listdir(WORD_BANK_DIR)):
        path = os.path.join(WORD_BANK_DIR, keyword, "definition.json")
        if keyword in roots or not os.path.isfile(path):
            continue
        with open(path) as f:
            definition = json.load(f).get("definition")
        if isinstance(definition, str) and definition.strip():
            rows.append((keyword, definition.strip()))
    return rows


def main():
    run_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = load_non_root_definitions()
    node_counts = tree_node_counts()
    done = pd.read_csv(LABELS_PATH) if os.path.exists(LABELS_PATH) else pd.DataFrame()
    labelled = set(done["keyword"]) if len(done) else set()
    todo = [r for r in rows if r[0] not in labelled]
    log(f"{len(rows):,} non-root keywords with a definition; {len(labelled):,} already labelled; {len(todo):,} to do")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map={"": "cuda"}, dtype=torch.bfloat16).eval()
    log(f"{MODEL_ID} loaded, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU")

    results = [done] if len(done) else []
    try:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start:start + BATCH_SIZE]
            labels = label_batch(batch, model, tokenizer)
            results.append(pd.DataFrame(
                [{"keyword": k, "label": label, "reason": reason, "n_tree_nodes": node_counts.get(k, 0),
                  "definition": d, "raw_output": "" if label != "unparsed" else raw}
                 for (k, d), (label, reason, raw) in zip(batch, labels)]))
            pd.concat(results, ignore_index=True).to_csv(LABELS_PATH, index=False)
            n_done = start + len(batch)
            if n_done % (BATCH_SIZE * 20) == 0 or n_done == len(todo):
                log(f"{n_done:,} of {len(todo):,} labelled ({(time.time() - run_start) / 60:.1f} min)")
    finally:
        del model
        torch.cuda.empty_cache()

    table = pd.read_csv(LABELS_PATH)
    counts = table["label"].value_counts().to_dict()
    in_trees = table[table["n_tree_nodes"] > 0]
    log(f"done: {counts}; generic keywords used in trees: {(in_trees['label'] == 'generic').sum():,} "
        f"({in_trees.loc[in_trees['label'] == 'generic', 'n_tree_nodes'].sum():,} tree nodes); "
        f"saved: {LABELS_PATH}; total {(time.time() - run_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
