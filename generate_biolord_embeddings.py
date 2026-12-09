"""
generate_biolord_embeddings.py

Baseline 1, baseline 2, the full tree embedding and the depth 2 tree
embedding with BioLORD-2023 (FremyCompany/BioLORD-2023) in place of
SapBERT. Same method and same code as the SapBERT and BERT runs; only the
model changes, and every file name ends in _biolord. Baseline 3 takes
hours and has its own script, generate_bl3_embeddings_biolord.py.

    Pass 1, raw vectors: generate_embeddings.py pass 1 (every word bank
        definition, no special tokens, six layer strategies, mean of the
        tokens of the keyword's first match in its definition).
        word_bank/<keyword>/raw_enc_biolord.json
    Baseline 1: generate_bl1_bl2_embeddings.py (the root's search phrase
        alone, mean of its tokens).
        context_trees/<root>/baseline1_embedding_biolord.json
    Baseline 2: the root's pass 1 vector, copied.
        context_trees/<root>/baseline2_embedding_biolord.json
    Pass 2, full tree: generate_embeddings.py pass 2 (depth 1 to 3, weight
        1 / (depth + 1)).
        context_trees/<root>/final_embedding_biolord.json
    Depth 2 tree: generate_level2_embeddings.py (root and children only).
        context_trees/<root>/final_embedding_level2_biolord.json

BioLORD-2023 is an MPNet model (12 layers, 768 dimensions, lowercases its
input), so the six layer strategies are the same as for SapBERT and BERT.

One difference from the SapBERT and BERT runs: the text goes through the
model WITH its special tokens (<s> ... </s>). Without them BioLORD's
layers 8 to 12 collapse: every token gets nearly the same vector, so
"asthma" and "bone fracture" had cosine 1.000 on the last layer (0.03
with the special tokens, and 0.80 for "asthma" / "bronchial asthma").
The special tokens are only context: their vectors are dropped
(layer_embeddings below), so only the text's own tokens are pooled, as
for the other models.

Logs (new names, the other models' logs are not touched):
    logs/embedding_log_biolord.csv
    logs/bl1_bl2_embedding_log_biolord.csv
    logs/final_embedding_log_biolord.csv
    logs/final_embedding_level2_log_biolord.csv

Run directly (GPU, research311 environment):

    python generate_biolord_embeddings.py

Author: Harsh Padsala
Date: 2026-11-27
"""

import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import generate_bl1_bl2_embeddings as bl
import generate_embeddings as ge
import generate_level2_embeddings as lv
from build_context_tree import CONTEXT_TREES_DIR

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_NAME = "FremyCompany/BioLORD-2023"
MODEL_TAG = "biolord"  # used in the file names

# The SapBERT scripts read these module constants; point them at BioLORD and _biolord files.
ge.MODEL_NAME = bl.MODEL_NAME = MODEL_NAME
ge.MODEL_TAG = bl.MODEL_TAG = MODEL_TAG
ge.RAW_FILE = bl.RAW_FILE = lv.RAW_FILE = f"raw_enc_{MODEL_TAG}.json"
ge.FINAL_FILE = f"final_embedding_{MODEL_TAG}.json"
ge.EMBEDDING_LOG_PATH = os.path.join("logs", f"embedding_log_{MODEL_TAG}.csv")
ge.FINAL_EMBEDDING_LOG_PATH = os.path.join("logs", f"final_embedding_log_{MODEL_TAG}.csv")
bl.BASELINE1_FILE = f"baseline1_embedding_{MODEL_TAG}.json"
bl.BASELINE2_FILE = f"baseline2_embedding_{MODEL_TAG}.json"
bl.BASELINE_LOG_PATH = os.path.join("logs", f"bl1_bl2_embedding_log_{MODEL_TAG}.csv")
lv.LEVEL_FILE = f"final_embedding_level{lv.MAX_DEPTH}_{MODEL_TAG}.json"
lv.LEVEL_LOG_PATH = os.path.join("logs", f"final_embedding_level{lv.MAX_DEPTH}_log_{MODEL_TAG}.csv")

log = ge.log


def layer_embeddings(text, model, tokenizer, device):
    """generate_embeddings.layer_embeddings with the special tokens in the
    model input; their vectors and offsets are dropped from the output, so
    callers see only the text's own tokens."""
    encoding = tokenizer(text, max_length=ge.MAX_LENGTH, truncation=True, add_special_tokens=True,
                         return_offsets_mapping=True, return_tensors="pt")
    offsets = encoding.pop("offset_mapping")[0].tolist()[1:-1]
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
    return offsets, {name: t[0, 1:-1].float().cpu().numpy() for name, t in layers.items()}


ge.layer_embeddings = bl.layer_embeddings = layer_embeddings  # used by pass 1 and baseline 1


def embed_baselines(model, tokenizer, device):
    """Baseline 1 and 2 for every root keyword with a tree (generate_bl1_bl2_embeddings.main without the model load)."""
    rows = []
    for root_file in bl.ROOT_FILES:
        with open(root_file) as f:
            roots = list(dict.fromkeys(line.strip() for line in f if line.strip()))
        rows += [{"root_keyword": root, "root_file": root_file} for root in roots]

    for row in rows:
        tree_dir = os.path.join(CONTEXT_TREES_DIR, row["root_keyword"])
        if not os.path.exists(os.path.join(tree_dir, "tree.json")):
            row.update(text=None, n_tokens=None, bl1_saved=False, bl2_saved=False, note="no context tree")
            continue
        entry = bl.baseline1_embedding(row["root_keyword"], model, tokenizer, device)
        with open(os.path.join(tree_dir, bl.BASELINE1_FILE), "w") as f:
            json.dump(entry, f)
        bl2 = bl.baseline2_embedding(row["root_keyword"])
        if bl2 is not None:
            with open(os.path.join(tree_dir, bl.BASELINE2_FILE), "w") as f:
                json.dump(bl2, f)
        row.update(text=entry["text"], n_tokens=entry["n_tokens"], bl1_saved=True, bl2_saved=bl2 is not None,
                   note="" if bl2 is not None else f"no baseline 2 vector in {bl.RAW_FILE}")

    baseline_log = pd.DataFrame(rows, columns=["root_keyword", "root_file", "text", "n_tokens",
                                               "bl1_saved", "bl2_saved", "note"])
    baseline_log.to_csv(bl.BASELINE_LOG_PATH, index=False)
    log(f"baselines: {len(baseline_log):,} root keywords, baseline 1 saved {baseline_log['bl1_saved'].sum():,}, "
        f"baseline 2 saved {baseline_log['bl2_saved'].sum():,}, "
        f"{(baseline_log['note'] == 'no context tree').sum()} without a context tree skipped; log: {bl.BASELINE_LOG_PATH}")


def main():
    run_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}")
    try:
        raw_encs = ge.embed_word_bank(model, tokenizer, device)  # pass 1, needed by baseline 2 and the trees
        embed_baselines(model, tokenizer, device)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    ge.embed_trees(raw_encs)  # pass 2, full tree
    lv.main()  # depth 2 tree, from the raw_enc_biolord.json files just written
    log(f"done, total {time.time() - run_start:.0f}s")


if __name__ == "__main__":
    main()
