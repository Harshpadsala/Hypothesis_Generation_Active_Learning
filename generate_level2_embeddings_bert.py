"""
generate_level2_embeddings_bert.py

generate_level2_embeddings.py with the bert-base-uncased vectors in place
of the SapBERT ones: a tree embedding from the root (depth 1) and its
children (depth 2) only, depth 3 left out. Same code, weight 1 / (depth + 1),
six layer strategies; only the input vectors and the file names change.

Input: word_bank/<k>/raw_enc_bert.json (generate_bert_embeddings.py pass 1).
No model and no GPU, so run generate_bert_embeddings.py first.

Saved beside the full BERT tree embedding:
    context_trees/<root>/final_embedding_level2_bert.json
        {"keyword", "model", "levels", "n_nodes", "nodes_without_vectors", "final_embedding": {layer: [768 floats]}}

Log: logs/final_embedding_level2_log_bert.csv, one row per tree.
The SapBERT level 2 files and log are not touched.

Run directly (research311 environment):

    python generate_level2_embeddings_bert.py

Author: Harsh Padsala
Date: 2026-11-24
"""

import os

import generate_embeddings as ge
import generate_level2_embeddings as lv

MODEL_NAME = "bert-base-uncased"
MODEL_TAG = "bert"  # used in the file names

# generate_level2_embeddings reads these module constants; point them at BERT and _bert files.
ge.MODEL_NAME = MODEL_NAME  # the "model" field of the saved files
lv.RAW_FILE = f"raw_enc_{MODEL_TAG}.json"
lv.LEVEL_FILE = f"final_embedding_level{lv.MAX_DEPTH}_{MODEL_TAG}.json"
lv.LEVEL_LOG_PATH = os.path.join("logs", f"final_embedding_level{lv.MAX_DEPTH}_log_{MODEL_TAG}.csv")


if __name__ == "__main__":
    lv.main()
