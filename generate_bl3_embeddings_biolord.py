"""
generate_bl3_embeddings_biolord.py

Baseline 3 (generate_bl3_embeddings.py) with BioLORD-2023 in place of
SapBERT: for each root keyword, the mean over up to 100,000 abstracts of
the keyword's vector in the first sentence that contains it. Same code,
same abstracts (random subset with seed 42) and sentences; only the model
and the file names change.

Saved as context_trees/<root>/baseline3_embedding_biolord.json, same
shape as baseline3_embedding_sapbert.json. A root whose file exists is
skipped, so a stopped run continues where it stopped.

Log: logs/bl3_embedding_log_biolord.csv. The SapBERT files and log are
not touched.

As in generate_biolord_embeddings.py, each sentence goes through the
model with its special tokens (<s> ... </s>), because BioLORD's last
layers collapse without them; only the keyword's tokens are pooled. The
window around the keyword is still MAX_TOKENS tokens, plus the two
special tokens.

The SapBERT run took about 3.7 h; BioLORD-2023 has the same size, so
expect about the same.

Run directly (GPU, research311 environment):

    python generate_bl3_embeddings_biolord.py

Author: Harsh Padsala
Date: 2026-11-27
"""

import os

import generate_bl3_embeddings as bl3

MODEL_NAME = "FremyCompany/BioLORD-2023"
MODEL_TAG = "biolord"  # used in the file names

# generate_bl3_embeddings reads these module constants; point them at BioLORD and _biolord files.
bl3.MODEL_NAME = MODEL_NAME
bl3.BASELINE3_FILE = f"baseline3_embedding_{MODEL_TAG}.json"
bl3.BL3_LOG_PATH = os.path.join("logs", f"bl3_embedding_log_{MODEL_TAG}.csv")

keyword_token_windows_plain = bl3.keyword_token_windows


def keyword_token_windows(sentences, spans, tokenizer):
    """bl3.keyword_token_windows with <s> before and </s> after each
    (possibly cut) sentence; the keyword token indices move by one."""
    all_ids, all_keyword_tokens, n_cut = keyword_token_windows_plain(sentences, spans, tokenizer)
    all_ids = [[tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id] for ids in all_ids]
    all_keyword_tokens = [[i + 1 for i in tokens] for tokens in all_keyword_tokens]
    return all_ids, all_keyword_tokens, n_cut


bl3.keyword_token_windows = keyword_token_windows  # used by bl3.baseline3_embedding


if __name__ == "__main__":
    bl3.main()
