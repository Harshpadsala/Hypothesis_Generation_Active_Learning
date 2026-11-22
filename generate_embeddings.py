"""
generate_embeddings.py

SapBERT embeddings for the word bank definitions and a final embedding
for every context tree. Run after the context trees are complete
(build_context_tree.py, then post_context_tree_Generateion_retries.py).

The method is the one in Hypothesis_Generation_Active_Learning
(hierarchical_emb_tree_builder.py, hierarchical_embedding_pipeline.py),
with SapBERT in place of bert-base-uncased. Tested in
embeddings/01_sapbert_embedding_test.ipynb.

Pass 1, raw embedding, one per word bank keyword:
    1. The keyword's definition goes through SapBERT once: no special
       tokens (no [CLS] or [SEP]), MAX_LENGTH tokens with truncation, all
       hidden states.
    2. Six layer strategies per token (LAYERS):
           first        word embedding lookup only
           first_two    mean of the word embedding and layer 1
           first_three  mean of the word embedding and layers 1 and 2
           last         layer 12
           last_two     mean of layers 11 and 12
           last_three   mean of layers 10 to 12
    3. The keyword is found in its definition as plain text, ignoring
       case, in any of its search forms (build_context_tree.search_forms_for:
       "_" as a space, brackets as written and bare). Whatever comes right
       before or after it does not matter ("DAA" is found in "(DAAs)").
       Only the first occurrence is used. Its vector is the mean of the
       tokens that overlap it (punctuation tokens inside it included).
    4. Saved as word_bank/<keyword>/raw_enc_sapbert.json:
           {"keyword", "model", "search_forms", "match", "raw_enc": {layer: [768 floats]}}
       A keyword not found in its definition gets "match": null and an
       empty raw_enc.

Pass 2, final embedding, one per tree (after pass 1 is complete):
    Every node of tree.json contributes its keyword's raw vector with
    weight 1 / (depth + 1) (root depth 1); a keyword at several nodes
    counts once per node. final = sum(weight * vector) / sum(weight), one
    vector per layer strategy. Nodes whose keyword has no vector are left
    out and counted. A tree whose root has no vector gets no final
    embedding (its root is not represented), e.g. encenicline.
    Saved as context_trees/<root>/final_embedding_sapbert.json:
        {"keyword", "model", "n_nodes", "nodes_without_vectors", "final_embedding": {layer: [768 floats]}}

Both passes recompute everything on every run (about 13 ms per definition
on the GPU), so the embeddings always match the current definitions and
trees.

Logs:
    logs/embedding_log.csv        one row per word bank keyword: match, has_vector
    logs/final_embedding_log.csv  one row per tree: n_nodes, nodes_without_vectors, saved

Run directly (GPU, research311 environment):

    python generate_embeddings.py

Author: Harsh Padsala
Date: 2026-11-14
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from build_context_tree import CONTEXT_TREES_DIR, WORD_BANK_DIR, search_forms_for

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_NAME = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
MODEL_TAG = "sapbert"  # used in the file names
LAYERS = ["first", "first_two", "first_three", "last", "last_two", "last_three"]
MAX_LENGTH = 512

RAW_FILE = f"raw_enc_{MODEL_TAG}.json"
FINAL_FILE = f"final_embedding_{MODEL_TAG}.json"
EMBEDDING_LOG_PATH = os.path.join("logs", "embedding_log.csv")
FINAL_EMBEDDING_LOG_PATH = os.path.join("logs", "final_embedding_log.csv")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def layer_embeddings(text, model, tokenizer, device):
    """One SapBERT pass over `text`, no special tokens.

    Parameters
    ----------
    text : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    tuple[list[tuple[int, int]], dict[str, numpy.ndarray]]
        Character offsets of each token, and {layer: (tokens, 768)} for
        the LAYERS strategies.
    """
    encoding = tokenizer(text, max_length=MAX_LENGTH, truncation=True, add_special_tokens=False,
                         return_offsets_mapping=True, return_tensors="pt")
    offsets = encoding.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(device) for k, v in encoding.items()}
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
    return offsets, {name: t[0].float().cpu().numpy() for name, t in layers.items()}


def first_match(text, keyword):
    """Character span of the first occurrence of any of the keyword's
    search forms in `text`, ignoring case; the longest form if two start
    at the same place.

    Returns
    -------
    tuple[tuple[int, int] or None, list[str]]
        (span or None, search_forms)
    """
    forms, _ = search_forms_for(keyword)
    lower = text.lower()
    found = [(lower.find(form.lower()), -len(form)) for form in forms if form and lower.find(form.lower()) >= 0]
    if not found:
        return None, forms
    start, neg_len = min(found)
    return (start, start - neg_len), forms


def raw_embedding(keyword, definition, model, tokenizer, device):
    """Pass 1 entry for one keyword: the mean vector of the tokens that
    overlap the keyword's first occurrence in its definition, per layer.

    Returns
    -------
    dict
        keyword, model, search_forms, match (None if not found), raw_enc ({} if not found).
    """
    offsets, layers = layer_embeddings(definition, model, tokenizer, device)
    span, forms = first_match(definition, keyword)
    raw_enc, match = {}, None
    if span is not None:
        start, end = span
        tokens = [i for i, (s, e) in enumerate(offsets) if s < end and e > start]
        if tokens:  # empty only if the match lies past the MAX_LENGTH token limit
            match = definition[start:end]
            raw_enc = {name: layers[name][tokens].mean(axis=0).tolist() for name in LAYERS}
    return {"keyword": keyword, "model": MODEL_NAME, "search_forms": forms, "match": match, "raw_enc": raw_enc}


def nodes(node):
    yield node
    for child in node.get("children", []):
        yield from nodes(child)


def final_embedding(tree, raw_encs):
    """Pass 2 for one tree: depth-weighted mean of its nodes' raw vectors,
    weight 1 / (depth + 1).

    Parameters
    ----------
    tree : dict
        tree.json root node.
    raw_encs : dict[str, dict]
        {keyword: raw_enc} from pass 1.

    Returns
    -------
    dict
        keyword, model, n_nodes, nodes_without_vectors, final_embedding
        ({} if no node has a vector).
    """
    sums = {name: None for name in LAYERS}
    weight_total = 0.0
    n_nodes = n_without = 0
    for node in nodes(tree):
        n_nodes += 1
        raw_enc = raw_encs.get(node["keyword"])
        if not raw_enc:
            n_without += 1
            continue
        weight = 1.0 / (node["depth"] + 1)
        for name in LAYERS:
            weighted = weight * np.asarray(raw_enc[name])
            sums[name] = weighted if sums[name] is None else sums[name] + weighted
        weight_total += weight
    final = {name: (sums[name] / weight_total).tolist() for name in LAYERS} if weight_total else {}
    return {"keyword": tree["keyword"], "model": MODEL_NAME, "n_nodes": n_nodes,
            "nodes_without_vectors": n_without, "final_embedding": final}


def embed_word_bank(model, tokenizer, device):
    """Pass 1 for every word bank keyword with a definition. Returns {keyword: raw_enc}."""
    raw_encs, rows = {}, []
    keywords = sorted(k for k in os.listdir(WORD_BANK_DIR)
                      if os.path.isfile(os.path.join(WORD_BANK_DIR, k, "definition.json")))
    start = time.time()
    for position, keyword in enumerate(keywords, start=1):
        with open(os.path.join(WORD_BANK_DIR, keyword, "definition.json")) as f:
            definition = json.load(f).get("definition")
        if not isinstance(definition, str) or not definition.strip():
            rows.append({"keyword": keyword, "match": None, "has_vector": False, "note": "no definition"})
            continue
        entry = raw_embedding(keyword, definition, model, tokenizer, device)
        with open(os.path.join(WORD_BANK_DIR, keyword, RAW_FILE), "w") as f:
            json.dump(entry, f)
        raw_encs[keyword] = entry["raw_enc"]
        rows.append({"keyword": keyword, "match": entry["match"], "has_vector": bool(entry["raw_enc"]),
                     "note": "" if entry["raw_enc"] else "keyword not in definition"})
        if position % 1000 == 0:
            log(f"pass 1: {position:,} of {len(keywords):,} keywords, {time.time() - start:.0f}s")

    keyword_log = pd.DataFrame(rows, columns=["keyword", "match", "has_vector", "note"])
    keyword_log.to_csv(EMBEDDING_LOG_PATH, index=False)
    log(f"pass 1: {keyword_log['has_vector'].sum():,} of {len(keyword_log):,} word bank keywords have a vector "
        f"({time.time() - start:.0f}s); log: {EMBEDDING_LOG_PATH}")
    return raw_encs


def embed_trees(raw_encs):
    """Pass 2 for every tree in CONTEXT_TREES_DIR."""
    rows = []
    start = time.time()
    for root in sorted(os.listdir(CONTEXT_TREES_DIR)):
        tree_path = os.path.join(CONTEXT_TREES_DIR, root, "tree.json")
        if not os.path.exists(tree_path):
            continue
        with open(tree_path) as f:
            tree = json.load(f)
        out_path = os.path.join(CONTEXT_TREES_DIR, root, FINAL_FILE)
        result = final_embedding(tree, raw_encs)
        root_has_vector = bool(raw_encs.get(tree["keyword"]))
        saved = root_has_vector and bool(result["final_embedding"])
        if saved:
            with open(out_path, "w") as f:
                json.dump(result, f)
        elif os.path.exists(out_path):
            os.remove(out_path)  # an older final embedding would no longer match the tree
        rows.append({"root": root, "n_nodes": result["n_nodes"], "nodes_without_vectors": result["nodes_without_vectors"],
                     "saved": saved, "note": "" if saved else "root keyword has no vector"})

    tree_log = pd.DataFrame(rows, columns=["root", "n_nodes", "nodes_without_vectors", "saved", "note"])
    tree_log.to_csv(FINAL_EMBEDDING_LOG_PATH, index=False)
    log(f"pass 2: {tree_log['saved'].sum():,} of {len(tree_log):,} trees have a final embedding; "
        f"not saved: {tree_log.loc[~tree_log['saved'], 'root'].tolist()}; "
        f"{(tree_log['nodes_without_vectors'] > 0).sum()} trees have nodes without vectors "
        f"({time.time() - start:.0f}s); log: {FINAL_EMBEDDING_LOG_PATH}")


def main():
    run_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}")
    try:
        raw_encs = embed_word_bank(model, tokenizer, device)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    embed_trees(raw_encs)
    log(f"done, total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
