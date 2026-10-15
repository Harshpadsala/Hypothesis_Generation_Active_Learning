"""
build_cluster_representatives.py

Builds the final per-keyword cluster representative file: runs the
clustering pipeline from cluster_keyword.py, attaches the actual
chunk_text for each winning chunk, and verifies that text against the
embedding already stored for it in chunk_embeddings.duckdb.

Input:  KEYWORDS (list of str, set below)
Output: one CSV per keyword in cluster_representatives/, each with
        chunk_text and embedding_verification_score columns added on
        top of what cluster_keyword.py produces.

Run directly:

    python build_cluster_representatives.py

Edit the KEYWORDS list below to change which keywords are processed.

Author: Harsh Padsala
Updated: 2026-10-07 (timing checkpoints for every step after clustering:
model loading, chunk text lookup, embedding verification, CSV save)
"""

import os
import time

import numpy as np
import pandas as pd
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from cluster_keyword import (
    get_matching_abstracts,
    # filter_to_english,  # CHANGE: no longer imported/used, matches_df is already English-only
    get_chunks_for_abstracts,
    choose_k,
    cluster_chunks_and_select_representatives,
    _checkpoint,  # CHANGE (2026-10-07): shared timing/memory checkpoint printer
)

# Must match embed_abstracts_chunked.py exactly. If that script's
# chunking parameters ever change, the chunk boundaries reconstructed
# here will drift from the chunk_ids already stored in
# chunk_embeddings.duckdb, and the verification step below will catch it.
#
# SentenceTransformer resolves the short name "all-MiniLM-L6-v2" through
# its own internal mapping; AutoTokenizer needs the full Hub repo id.
# Hence two constants pointing at the same underlying model.
ENCODER_MODEL_NAME = "all-MiniLM-L6-v2"
TOKENIZER_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 256
OVERLAP_SENTENCES = 1

# Minimum cosine similarity a reconstructed chunk's re-embedding must
# hit against its stored embedding. Below this, chunking is assumed to
# have drifted from what was originally embedded.
SIMILARITY_WARNING_THRESHOLD = 0.999

OUTPUT_DIR = "cluster_representatives"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Keywords to process when this script is run directly. Edit this list
# to change what gets processed, no command-line arguments needed.
# KEYWORDS = ["endometriosis", "covid", "asthma", "ketamine"]
KEYWORDS = ["covid"]


def reconstruct_chunk_sentences(sentences, tokenizer, max_tokens=MAX_TOKENS, overlap_sentences=OVERLAP_SENTENCES):
    """
    Reproduce embed_abstracts_chunked.py's sentence chunking logic
    exactly: whole sentences only, sentence-level overlap between
    consecutive chunks, and a raw token-window fallback for any single
    sentence that exceeds max_tokens on its own.

    Parameters
    ----------
    sentences : list[str]
        Sentences of one abstract, in order (e.g. from nltk.sent_tokenize).
    tokenizer : transformers.PreTrainedTokenizer
        Same tokenizer used at embedding time, so token counts here
        match what the embedding model actually saw.
    max_tokens : int
        Maximum token count per chunk.
    overlap_sentences : int
        Number of trailing sentences carried into the next chunk.

    Returns
    -------
    list[str]
        Chunk texts, in order, so chunk_id is just the index into this list.
    """
    if not sentences:
        return []

    sentence_token_ids = tokenizer(sentences, add_special_tokens=False)["input_ids"]
    sentence_lengths = [len(ids) for ids in sentence_token_ids]

    chunks = []
    current = []      # sentence indices belonging to the in-progress chunk
    current_len = 0   # running token count of the in-progress chunk

    for idx, sent_len in enumerate(sentence_lengths):
        # A single sentence longer than max_tokens on its own: close out
        # whatever chunk is in progress, then split just this sentence
        # into raw token windows.
        if sent_len > max_tokens:
            if current:
                chunks.append(" ".join(sentences[i] for i in current))
                current, current_len = [], 0
            token_ids = sentence_token_ids[idx]
            for i in range(0, len(token_ids), max_tokens):
                chunks.append(tokenizer.decode(token_ids[i:i + max_tokens]))
            continue

        # Adding this sentence would overflow the current chunk: close it
        # out, then start the next one with the overlap sentences carried
        # over from the chunk that just closed.
        if current_len + sent_len > max_tokens and current:
            chunks.append(" ".join(sentences[i] for i in current))
            overlap = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current = overlap.copy()
            current_len = sum(sentence_lengths[i] for i in current)

            # If even the overlap plus this next sentence overflows,
            # drop the overlap for this one transition.
            if current_len + sent_len > max_tokens:
                current, current_len = [], 0

        current.append(idx)
        current_len += sent_len

    if current:
        chunks.append(" ".join(sentences[i] for i in current))

    return chunks


def build_chunk_text_lookup(representatives_df, matches_df, tokenizer):
    """
    Build a {(doc_id, chunk_id): chunk_text} lookup for only the
    (doc_id, chunk_id) pairs that won a cluster, not every chunk that
    was clustered.

    Parameters
    ----------
    representatives_df : pandas.DataFrame
        Output of cluster_chunks_and_select_representatives, one row
        per cluster with doc_id and chunk_id identifying the winning chunk.
    matches_df : pandas.DataFrame
        doc_id, abstract for every matched abstract, used to look up
        source text for chunking.
    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer matching TOKENIZER_MODEL_NAME.

    Returns
    -------
    dict[(int, int), str]
        chunk_text keyed by (doc_id, chunk_id).
    """
    winning_doc_ids = representatives_df["doc_id"].drop_duplicates()

    lookup = {}
    for doc_id in winning_doc_ids:
        abstract = matches_df.loc[matches_df["doc_id"] == doc_id, "abstract"].values[0]
        sentences = sent_tokenize(abstract)
        text_chunks = reconstruct_chunk_sentences(sentences, tokenizer)
        for chunk_id, chunk_text in enumerate(text_chunks):
            lookup[(doc_id, chunk_id)] = chunk_text

    return lookup


def score_chunk_text_against_stored_embeddings(representatives_df, chunks_df, encoder_model):
    """
    Re-embed each representative's chunk_text and compare it, by
    cosine similarity, against the embedding already stored for that
    exact (doc_id, chunk_id) in chunk_embeddings.duckdb. A score at or
    near 1.0 confirms the reconstructed chunk matches what was
    originally embedded; anything lower means chunking has drifted.

    Parameters
    ----------
    representatives_df : pandas.DataFrame
        Must already have a chunk_text column.
    chunks_df : pandas.DataFrame
        doc_id, chunk_id, embedding for every chunk retrieved for the
        current keyword's matches.
    encoder_model : sentence_transformers.SentenceTransformer
        Model matching ENCODER_MODEL_NAME, used to re-embed chunk_text.

    Returns
    -------
    pandas.DataFrame
        representatives_df with an added embedding_verification_score column.
    """
    scores = []
    # CHANGE (2026-10-07): time spent scanning chunks_df for each
    # representative's stored embedding vs. re-encoding its text, summed
    # over all representatives and reported after the loop.
    lookup_seconds = 0.0
    encode_seconds = 0.0

    for _, row in representatives_df.iterrows():
        step = time.time()
        stored_row = chunks_df[
            (chunks_df["doc_id"] == row["doc_id"]) & (chunks_df["chunk_id"] == row["chunk_id"])
        ]
        lookup_seconds += time.time() - step
        if len(stored_row) == 0 or not row["chunk_text"]:
            scores.append(np.nan)
            continue

        stored_embedding = np.array(stored_row["embedding"].values[0])
        step = time.time()
        reconstructed_embedding = encoder_model.encode(row["chunk_text"])
        encode_seconds += time.time() - step
        similarity = np.dot(stored_embedding, reconstructed_embedding) / (
            np.linalg.norm(stored_embedding) * np.linalg.norm(reconstructed_embedding)
        )
        scores.append(similarity)

    print(
        f"  [checkpoint] [post-clustering] verification detail: "
        f"stored-embedding lookups in chunks_df {lookup_seconds:.1f}s | "
        f"re-encoding chunk_text {encode_seconds:.1f}s | rows scanned per lookup={len(chunks_df):,}"
    )

    representatives_df = representatives_df.copy()
    representatives_df["embedding_verification_score"] = scores

    below_threshold = representatives_df[
        representatives_df["embedding_verification_score"] < SIMILARITY_WARNING_THRESHOLD
    ]
    if len(below_threshold) > 0:
        print(
            f"WARNING: {len(below_threshold)} chunk(s) fell below the verification "
            f"threshold ({SIMILARITY_WARNING_THRESHOLD}); chunking may have drifted "
            f"from what was originally embedded:"
        )
        print(below_threshold[["doc_id", "chunk_id", "embedding_verification_score"]])
    else:
        print(f"All {len(representatives_df)} chunks verified (score >= {SIMILARITY_WARNING_THRESHOLD})")

    return representatives_df


def build_representatives_csv(keyword, output_dir=None):
    """
    Run the clustering pipeline for `keyword`, attach chunk_text to
    each representative, verify it against the stored embedding, and
    save the result.

    Parameters
    ----------
    keyword : str
        Keyword to search for and cluster, matched as an exact whole
        word (see cluster_keyword.get_matching_abstracts).
    output_dir : str or None
        Directory to save clusters_<keyword>.csv into. Defaults to
        OUTPUT_DIR if not given.

    Returns
    -------
    pandas.DataFrame or None
        One row per cluster representative, with chunk_text and
        embedding_verification_score added. None if no matching
        abstracts were found for `keyword` (matches_df is read from
        English_Abstracts.duckdb, already English-only, so there is no
        separate language filtering step here).
    """
    func_start = time.time()
    step_start = time.time()
    matches_df = get_matching_abstracts(keyword)
    print(f"[timing] Abstract loading ('{keyword}'): {time.time() - step_start:.1f}s")
    print(f"Matched abstracts for '{keyword}': {len(matches_df):,}")  # TEMP diagnostic
    if len(matches_df) == 0:
        print(f"No matches found for '{keyword}'.")
        return None

    # CHANGE: this used to be here before chunk retrieval:
    #
    # step_start = time.time()
    # matches_df = filter_to_english(matches_df)
    # print(f"[timing] Language detection ('{keyword}'): {time.time() - step_start:.1f}s")
    # if len(matches_df) == 0:
    #     print(f"No English abstracts remain for '{keyword}' after filtering.")
    #     return None
    #
    # Removed: matches_df already came from English_Abstracts.duckdb via
    # get_matching_abstracts above, so this step is no longer needed.

    step_start = time.time()
    chunks_df = get_chunks_for_abstracts(matches_df)
    k = choose_k(len(matches_df))
    representatives_df, k = cluster_chunks_and_select_representatives(chunks_df, matches_df, k)
    print(f"[timing] Clustering & representative selection ('{keyword}'): {time.time() - step_start:.1f}s")

    # CHANGE (2026-10-07): every step below was previously untimed.
    step = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL_NAME)
    encoder_model = SentenceTransformer(ENCODER_MODEL_NAME)
    _checkpoint("[post-clustering] load tokenizer + encoder", step)

    step = time.time()
    chunk_text_lookup = build_chunk_text_lookup(representatives_df, matches_df, tokenizer)
    representatives_df = representatives_df.copy()
    representatives_df["chunk_text"] = representatives_df.apply(
        lambda row: chunk_text_lookup.get((row["doc_id"], row["chunk_id"]), ""),
        axis=1,
    )
    _checkpoint("[post-clustering] rebuild chunk_text for winning chunks", step, docs=representatives_df["doc_id"].nunique())

    step = time.time()
    representatives_df = score_chunk_text_against_stored_embeddings(representatives_df, chunks_df, encoder_model)
    _checkpoint("[post-clustering] embedding verification TOTAL", step)

    step = time.time()
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, f"clusters_{keyword}.csv")
    representatives_df.to_csv(out_path, index=False)
    print(f"Saved {len(representatives_df)} representatives to {out_path}")
    _checkpoint("[post-clustering] save CSV", step)

    _checkpoint(f"[build_representatives_csv] TOTAL for '{keyword}'", func_start)
    return representatives_df


def main():
    """Run build_representatives_csv for every keyword in KEYWORDS."""
    for keyword in KEYWORDS:
        print(f"\n{'=' * 60}")
        print(f"Processing: '{keyword}'")
        print(f"{'=' * 60}")
        build_representatives_csv(keyword)


if __name__ == "__main__":
    main()