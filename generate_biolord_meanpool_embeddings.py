"""
generate_biolord_meanpool_embeddings.py

BioLORD-2023 embeddings for the medical context trees
(build_medical_trees.py), with each keyword represented by the MEAN OF ALL
TOKENS OF ITS WHOLE DEFINITION, which is how BioLORD-2023 makes its
sentence vectors, instead of the mean of the keyword's own tokens in the
definition (generate_biolord_embeddings.py).

Raw vectors, one per medical word bank keyword:
    The keyword's definition (medical_word_bank/<k>/definition.json, the
    medical definition where there is one) goes through BioLORD-2023 once,
    with its special tokens <s> ... </s> (BioLORD's last layers collapse
    without them), MAX_LENGTH tokens with truncation (no definition is
    longer: median 42, at most 224 tokens). The vector is the mean of all
    tokens, special tokens included, as sentence-transformers does, for each
    of the six layer strategies of generate_embeddings.py (LAYERS). Not
    normalised; cosine similarity does not need it.
    Saved as medical_word_bank/<k>/raw_enc_biolord_meanpool.json:
        {"keyword", "model", "pooling", "text", "n_tokens", "raw_enc": {layer: [768 floats]}}

Per root, in medical_context_trees/<root>/:
    baseline1_embedding_biolord_meanpool.json
        Baseline 1: the root's search phrase alone (build_context_tree.search_forms_for:
        "_" as a space, a keyword wrapped in brackets without them), mean of
        all its tokens, special tokens included.
        {"keyword", "model", "pooling", "text", "n_tokens", "embedding": {layer: [768 floats]}}
    baseline2_embedding_biolord_meanpool.json
        Baseline 2: the root's raw vector (its whole definition; roots keep
        their original definition).
        {"keyword", "model", "pooling", "text", "n_tokens", "source", "embedding": {layer: [768 floats]}}
    final_embedding_level2_biolord_meanpool.json
        Our pipeline: the medical tree cut after depth 2 (root and
        children), each node's raw vector with weight 1 / (depth + 1)
        (generate_embeddings.final_embedding).
        {"keyword", "model", "pooling", "levels", "n_nodes", "nodes_without_vectors", "final_embedding": {layer: [768 floats]}}
Baseline 3 has its own script, generate_bl3_embeddings_biolord_meanpool.py.

Logs:
    logs/embedding_log_biolord_meanpool.csv         one row per medical word bank keyword
    logs/final_embedding_log_biolord_meanpool.csv   one row per root

Run directly (GPU, research311 environment), after build_medical_trees.py:

    python generate_biolord_meanpool_embeddings.py

Author: Harsh Padsala
Date: 2026-11-30
"""

import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from build_context_tree import search_forms_for
from build_medical_trees import MEDICAL_TREES_DIR, MEDICAL_WORD_BANK_DIR
from generate_embeddings import LAYERS, MAX_LENGTH, final_embedding, log
from generate_level2_embeddings import cut_tree

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_NAME = "FremyCompany/BioLORD-2023"
MODEL_TAG = "biolord_meanpool"  # used in the file names
POOLING = "mean of all tokens of the text, special tokens included"
MAX_DEPTH = 2  # root is depth 1

RAW_FILE = f"raw_enc_{MODEL_TAG}.json"
BASELINE1_FILE = f"baseline1_embedding_{MODEL_TAG}.json"
BASELINE2_FILE = f"baseline2_embedding_{MODEL_TAG}.json"
LEVEL_FILE = f"final_embedding_level{MAX_DEPTH}_{MODEL_TAG}.json"
EMBEDDING_LOG_PATH = os.path.join("logs", f"embedding_log_{MODEL_TAG}.csv")
FINAL_LOG_PATH = os.path.join("logs", f"final_embedding_log_{MODEL_TAG}.csv")


def mean_pooled(text, model, tokenizer, device):
    """Mean of all tokens of `text` (special tokens included), per layer strategy.

    Returns
    -------
    tuple[int, dict[str, list[float]]]
        (number of tokens, {layer: 768 floats})
    """
    inputs = tokenizer(text, max_length=MAX_LENGTH, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = model(**inputs).hidden_states  # input embeddings + 12 layers, each (1, tokens, 768)
        word = model.embeddings.word_embeddings(inputs["input_ids"])  # lookup only, as the old 'first'
    layers = {
        "first": word,
        "first_two": torch.stack([word, hidden[1]]).mean(dim=0),
        "first_three": torch.stack([word, hidden[1], hidden[2]]).mean(dim=0),
        "last": hidden[-1],
        "last_two": torch.stack(hidden[-2:]).mean(dim=0),
        "last_three": torch.stack(hidden[-3:]).mean(dim=0),
    }
    n_tokens = inputs["input_ids"].shape[1]
    return n_tokens, {name: t[0].mean(dim=0).float().cpu().tolist() for name, t in layers.items()}


def embed_word_bank(model, tokenizer, device):
    """Raw vector of every medical word bank keyword with a definition. Returns {keyword: entry}."""
    entries, rows = {}, []
    keywords = sorted(os.listdir(MEDICAL_WORD_BANK_DIR))
    start = time.time()
    for position, keyword in enumerate(keywords, start=1):
        with open(os.path.join(MEDICAL_WORD_BANK_DIR, keyword, "definition.json")) as f:
            definition_entry = json.load(f)
        definition = definition_entry.get("definition")
        if not isinstance(definition, str) or not definition.strip():
            rows.append({"keyword": keyword, "source": definition_entry.get("source"), "n_tokens": None,
                         "has_vector": False, "note": "no definition"})
            continue
        n_tokens, raw_enc = mean_pooled(definition, model, tokenizer, device)
        entry = {"keyword": keyword, "model": MODEL_NAME, "pooling": POOLING, "text": definition,
                 "n_tokens": n_tokens, "raw_enc": raw_enc}
        with open(os.path.join(MEDICAL_WORD_BANK_DIR, keyword, RAW_FILE), "w") as f:
            json.dump(entry, f)
        entries[keyword] = entry
        rows.append({"keyword": keyword, "source": definition_entry.get("source"), "n_tokens": n_tokens,
                     "has_vector": True, "note": ""})
        if position % 2000 == 0:
            log(f"raw vectors: {position:,} of {len(keywords):,} keywords, {time.time() - start:.0f}s")

    keyword_log = pd.DataFrame(rows, columns=["keyword", "source", "n_tokens", "has_vector", "note"])
    keyword_log.to_csv(EMBEDDING_LOG_PATH, index=False)
    log(f"raw vectors: {keyword_log['has_vector'].sum():,} of {len(keyword_log):,} keywords "
        f"({time.time() - start:.0f}s); log: {EMBEDDING_LOG_PATH}")
    return entries


def embed_trees(entries, model, tokenizer, device):
    """Baseline 1, baseline 2 and the depth 2 tree embedding for every medical tree."""
    raw_encs = {k: e["raw_enc"] for k, e in entries.items()}
    rows = []
    for root in sorted(os.listdir(MEDICAL_TREES_DIR)):
        tree_dir = os.path.join(MEDICAL_TREES_DIR, root)
        if not os.path.exists(os.path.join(tree_dir, "tree.json")):
            continue
        row = {"root": root, "bl1_saved": False, "bl2_saved": False, "final_saved": False,
               "n_nodes": None, "nodes_without_vectors": None, "note": ""}

        _, phrase = search_forms_for(root)
        n_tokens, embedding = mean_pooled(phrase, model, tokenizer, device)
        with open(os.path.join(tree_dir, BASELINE1_FILE), "w") as f:
            json.dump({"keyword": root, "model": MODEL_NAME, "pooling": POOLING, "text": phrase,
                       "n_tokens": n_tokens, "embedding": embedding}, f)
        row["bl1_saved"] = True

        root_entry = entries.get(root)
        if root_entry is None:
            row["note"] = "root keyword has no vector"
            rows.append(row)
            continue
        with open(os.path.join(tree_dir, BASELINE2_FILE), "w") as f:
            json.dump({"keyword": root, "model": MODEL_NAME, "pooling": POOLING, "text": root_entry["text"],
                       "n_tokens": root_entry["n_tokens"], "source": os.path.join(MEDICAL_WORD_BANK_DIR, root, RAW_FILE),
                       "embedding": root_entry["raw_enc"]}, f)
        row["bl2_saved"] = True

        with open(os.path.join(tree_dir, "tree.json")) as f:
            tree = cut_tree(json.load(f), MAX_DEPTH)
        result = final_embedding(tree, raw_encs)
        if result["final_embedding"]:
            result = {**result, "model": MODEL_NAME, "pooling": POOLING, "levels": MAX_DEPTH}
            with open(os.path.join(tree_dir, LEVEL_FILE), "w") as f:
                json.dump(result, f)
            row["final_saved"] = True
        row.update(n_nodes=result["n_nodes"], nodes_without_vectors=result["nodes_without_vectors"])
        rows.append(row)

    tree_log = pd.DataFrame(rows)
    tree_log.to_csv(FINAL_LOG_PATH, index=False)
    log(f"trees: {len(tree_log):,} roots; baseline 1 saved {tree_log['bl1_saved'].sum():,}, "
        f"baseline 2 saved {tree_log['bl2_saved'].sum():,}, depth {MAX_DEPTH} tree saved {tree_log['final_saved'].sum():,} "
        f"(median {tree_log['n_nodes'].median():.0f} nodes); log: {FINAL_LOG_PATH}")


def main():
    run_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}")
    try:
        entries = embed_word_bank(model, tokenizer, device)
        embed_trees(entries, model, tokenizer, device)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    log(f"done, total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
