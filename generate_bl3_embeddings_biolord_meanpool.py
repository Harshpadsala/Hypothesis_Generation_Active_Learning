"""
generate_bl3_embeddings_biolord_meanpool.py

Baseline 3 (generate_bl3_embeddings.py) with BioLORD-2023 and mean pooling
of the WHOLE SENTENCE, to match generate_biolord_meanpool_embeddings.py:
for each root keyword, the abstracts that contain it (at most 100,000, the
same random subset with seed 42), the first sentence with the keyword in
each, and the mean of ALL tokens of that sentence (special tokens <s> and
</s> included) instead of only the keyword's tokens; then the mean over
sentences. A sentence longer than MAX_TOKENS tokens is still cut to a
MAX_TOKENS window around the keyword (plus the two special tokens), and
that window is pooled. Same code otherwise; six layer strategies.

Saved as medical_context_trees/<root>/baseline3_embedding_biolord_meanpool.json
(same shape as baseline3_embedding_sapbert.json), for every root with a
medical tree, so run build_medical_trees.py first. A root whose file
exists is skipped, so a stopped run continues where it stopped.

Log: logs/bl3_embedding_log_biolord_meanpool.csv.

Expect about 7 to 8 hours (the keyword-token BioLORD run took 7.4 h).

Run directly (GPU, research311 environment):

    python generate_bl3_embeddings_biolord_meanpool.py

Author: Harsh Padsala
Date: 2026-11-30
"""

import os

import generate_bl3_embeddings as bl3
from build_medical_trees import MEDICAL_TREES_DIR

MODEL_NAME = "FremyCompany/BioLORD-2023"
MODEL_TAG = "biolord_meanpool"  # used in the file names

# generate_bl3_embeddings reads these module constants; point them at BioLORD and the medical trees.
bl3.MODEL_NAME = MODEL_NAME
bl3.CONTEXT_TREES_DIR = MEDICAL_TREES_DIR
bl3.BASELINE3_FILE = f"baseline3_embedding_{MODEL_TAG}.json"
bl3.BL3_LOG_PATH = os.path.join("logs", f"bl3_embedding_log_{MODEL_TAG}.csv")

keyword_token_windows_plain = bl3.keyword_token_windows


def keyword_token_windows(sentences, spans, tokenizer):
    """bl3.keyword_token_windows with <s> before and </s> after each
    (possibly cut) sentence, and every token of it pooled, not only the
    keyword's tokens."""
    all_ids, _, n_cut = keyword_token_windows_plain(sentences, spans, tokenizer)
    all_ids = [[tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id] for ids in all_ids]
    return all_ids, [list(range(len(ids))) for ids in all_ids], n_cut


bl3.keyword_token_windows = keyword_token_windows  # used by bl3.baseline3_embedding


if __name__ == "__main__":
    bl3.main()
