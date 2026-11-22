"""
build_cluster_representatives.py

Builds the final per-keyword cluster representative file: runs the
clustering pipeline from cluster_keyword.py, attaches the actual
chunk_text for each winning chunk, and verifies that text against the
embedding already stored for it in the english_chunk_embeddings files.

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
Updated: 2026-10-14 (uses the word index and the english_chunk_embeddings
files through cluster_keyword.py; abstracts are fetched only for the
winning chunks; the verification reads each stored embedding straight
from its row; the tokenizer and encoder are loaded once per run; see
CHANGE comments)
Updated: 2026-10-15 (log output reduced to one timestamped line per step
with its seconds; the checkpoint, memory and "Saved" lines are removed)
Updated: 2026-10-16 (NO_RESULT records why no result was produced, for the keyword log)
Updated: 2026-11-01 (50 or fewer abstracts: clustering is skipped, every
abstract is a winner with its first keyword chunk; see select_first_keyword_chunks)
Updated: 2026-11-01 (search_forms: a keyword is searched as one or more
forms whose doc_ids are merged, e.g. protamine_sulfate as "protamine sulfate",
(ABCD1) as "(ABCD1)" and "ABCD1"; file names keep the keyword)
"""

import gc
import os
import re
import time

import numpy as np
import pandas as pd
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from cluster_keyword import (
    get_matching_doc_ids,  # CHANGE (2026-10-14): was get_matching_abstracts
    get_chunks_for_doc_ids,  # CHANGE (2026-10-14): was get_chunks_for_abstracts
    get_abstracts_for_doc_ids,  # CHANGE (2026-10-14): new, abstracts of the winners only
    ABSTRACTS_PER_KEYWORD,  # CHANGE (2026-11-01): at or below this many abstracts, clustering is skipped
    choose_k,
    cluster_chunks_and_select_representatives,
)
from build_word_index import keyword_pattern  # CHANGE (2026-11-01): same whole word match as the search

# Must match embed_abstracts_chunked.py exactly. If that script's
# chunking parameters ever change, the chunk boundaries reconstructed
# here will drift from the chunk_ids already stored in
# the english_chunk_embeddings files, and the verification step below will catch it.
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

# Column order of clusters_<keyword>.csv. Unchanged from before the
# 2026-10-14 update, so everything that reads these files still works.
OUTPUT_COLUMNS = [
    "cluster_id", "cluster_size_chunks", "doc_id", "chunk_id",
    "distance_to_centroid", "abstract", "chunk_text", "embedding_verification_score",
]

# CHANGE (2026-10-14): the tokenizer and encoder (about 90 MB together)
# are loaded on first use and kept for the rest of the run, instead of
# being reloaded for every keyword. Only this one pair is ever held.
_tokenizer_and_encoder = None

# Keywords to process when this script is run directly. Edit this list
# to change what gets processed, no command-line arguments needed.
# KEYWORDS = ["endometriosis", "covid", "asthma", "ketamine"]
KEYWORDS = ["covid"]

# CHANGE (2026-10-16): why build_representatives_csv last returned None
# ("no documents found" or "no chunk embeddings found"), so the caller can
# record the reason. Overwritten on every call that returns None.
NO_RESULT = {"reason": ""}


def get_tokenizer_and_encoder():
    """
    Return (tokenizer, encoder_model), loading them on the first call only.

    Returns
    -------
    tuple
        (transformers.PreTrainedTokenizer, sentence_transformers.SentenceTransformer)
    """
    global _tokenizer_and_encoder
    if _tokenizer_and_encoder is None:
        step = time.time()
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL_NAME)
        encoder_model = SentenceTransformer(ENCODER_MODEL_NAME)
        first_parameter = next(encoder_model.parameters())
        size_mb = sum(p.numel() * p.element_size() for p in encoder_model.parameters()) / 1e6
        print(
            f"[{time.strftime('%H:%M:%S')}] encoder loaded on {first_parameter.device}, {size_mb:.0f} MB "
            f"(first keyword of the run only, {time.time() - step:.1f}s)"
        )
        _tokenizer_and_encoder = (tokenizer, encoder_model)
    return _tokenizer_and_encoder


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
        doc_id, abstract for at least the winning documents (since the
        2026-10-14 update, exactly those), used to look up source text
        for chunking.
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


def score_chunk_text_against_stored_embeddings(representatives_df, stored_embeddings, encoder_model):
    """
    Re-embed each representative's chunk_text and compare it, by
    cosine similarity, against the embedding already stored for that
    exact (doc_id, chunk_id) in the english_chunk_embeddings files. A
    score at or near 1.0 confirms the reconstructed chunk matches what
    was originally embedded; anything lower means chunking has drifted.

    CHANGE (2026-10-14): the stored embedding is read straight from the
    winner's matrix_row. It used to be found by scanning every chunk of
    the keyword for the matching (doc_id, chunk_id), once per cluster.

    Parameters
    ----------
    representatives_df : pandas.DataFrame
        Must already have chunk_text and matrix_row columns.
    stored_embeddings : numpy.ndarray
        The float32 embeddings array the clustering ran on, shape
        (n_chunks, dim). matrix_row indexes into it.
    encoder_model : sentence_transformers.SentenceTransformer
        Model matching ENCODER_MODEL_NAME, used to re-embed chunk_text.

    Returns
    -------
    pandas.DataFrame
        representatives_df with an added embedding_verification_score column.
    """
    scores = []

    for _, row in representatives_df.iterrows():
        if not row["chunk_text"]:
            scores.append(np.nan)
            continue

        stored_embedding = np.asarray(stored_embeddings[int(row["matrix_row"])], dtype=np.float64)
        reconstructed_embedding = encoder_model.encode(row["chunk_text"])
        similarity = np.dot(stored_embedding, reconstructed_embedding) / (
            np.linalg.norm(stored_embedding) * np.linalg.norm(reconstructed_embedding)
        )
        scores.append(similarity)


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

    return representatives_df


def select_first_keyword_chunks(search_forms, doc_ids, chunk_doc_ids, chunk_ids, tokenizer):
    """
    Pick one winning chunk per abstract without clustering: the first
    chunk whose text contains any of `search_forms`.

    CHANGE (2026-11-01): used instead of cluster_chunks_and_select_representatives
    when a keyword has ABSTRACTS_PER_KEYWORD (50) or fewer abstracts. With
    k = number of abstracts, k-means over chunks could leave a cluster
    empty (np.argmin of an empty cluster crashed, e.g. carbaphosphonate:
    4 abstracts, 6 chunks) and could pick the same abstract twice. Here
    every abstract is a winner exactly once.

    Parameters
    ----------
    search_forms : list[str]
        Forms the keyword was searched as (see build_representatives_csv).
    doc_ids : array like of int
        Matching abstracts, ABSTRACTS_PER_KEYWORD or fewer.
    chunk_doc_ids, chunk_ids : numpy.ndarray
        As returned by get_chunks_for_doc_ids, so matrix_row indexes the
        same embeddings array the verification step reads.
    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer matching TOKENIZER_MODEL_NAME, used to rebuild the chunks.

    Returns
    -------
    pandas.DataFrame
        Same columns as cluster_chunks_and_select_representatives:
        cluster_id (just the row number), cluster_size_chunks (chunks in
        that abstract), doc_id, chunk_id, distance_to_centroid (NaN, there
        is no centroid) and matrix_row. Abstracts with no stored chunk
        embedding are left out.
    """
    # Same whole word match as the search and add_context_windows.find_keyword_sentence_indices;
    # re.ASCII so \b treats letters like β the way DuckDB's search does.
    pattern = re.compile("|".join(f"(?:{keyword_pattern(form)})" for form in search_forms), re.IGNORECASE | re.ASCII)
    abstracts_df = get_abstracts_for_doc_ids(doc_ids).sort_values("doc_id")

    rows = []
    for doc_id, abstract in zip(abstracts_df["doc_id"], abstracts_df["abstract"]):
        stored_rows = np.flatnonzero(chunk_doc_ids == doc_id)
        if len(stored_rows) == 0:
            continue
        stored_chunk_ids = chunk_ids[stored_rows]

        text_chunks = reconstruct_chunk_sentences(sent_tokenize(abstract), tokenizer)
        keyword_chunk_ids = [i for i, text in enumerate(text_chunks) if pattern.search(text) and i in stored_chunk_ids]
        # Fallback when no stored chunk matches the regex: the abstract's first stored chunk.
        chunk_id = keyword_chunk_ids[0] if keyword_chunk_ids else int(stored_chunk_ids.min())

        rows.append({
            "cluster_id": len(rows),
            "cluster_size_chunks": len(stored_rows),
            "doc_id": int(doc_id),
            "chunk_id": int(chunk_id),
            "distance_to_centroid": np.nan,
            "matrix_row": int(stored_rows[stored_chunk_ids == chunk_id][0]),
        })

    return pd.DataFrame(rows)


def build_representatives_csv(keyword, output_dir=None, search_forms=None):
    """
    Run the clustering pipeline for `keyword`, attach chunk_text to
    each representative, verify it against the stored embedding, and
    save the result. With ABSTRACTS_PER_KEYWORD or fewer abstracts,
    clustering is skipped and every abstract is a representative (see
    select_first_keyword_chunks).

    Parameters
    ----------
    keyword : str
        Keyword to search for and cluster, matched as an exact whole
        word (see cluster_keyword.get_matching_doc_ids).
    output_dir : str or None
        Directory to save clusters_<keyword>.csv into. Defaults to
        OUTPUT_DIR if not given.
    search_forms : list[str] or None
        CHANGE (2026-11-01): texts actually searched for; their doc_ids
        are merged. E.g. ["protamine sulfate"] for protamine_sulfate,
        ["(ABCD1)", "ABCD1"] for (ABCD1). Defaults to [keyword]. The file
        name always uses `keyword`.

    Returns
    -------
    pandas.DataFrame or None
        One row per cluster representative, with the columns in
        OUTPUT_COLUMNS. None if no matching abstracts (or no chunk
        embeddings for them) were found for `keyword`. Documents come
        from English_Abstracts.duckdb, already English-only, so there is
        no separate language filtering step here.
    """
    now = lambda: time.strftime("%H:%M:%S")
    forms = search_forms or [keyword]  # CHANGE (2026-11-01)
    step = time.time()
    doc_ids = np.unique(np.concatenate([get_matching_doc_ids(form) for form in forms]))  # merged doc_ids of every form
    print(f"[{now()}] {keyword}: {len(doc_ids):,} documents found ({time.time() - step:.1f}s)")
    if len(doc_ids) == 0:
        print(f"[{now()}] {keyword}: no matches found")
        NO_RESULT["reason"] = "no documents found"  # CHANGE (2026-10-16): read by build_context_tree.py for its keyword log
        if forms != [keyword]:
            NO_RESULT["reason"] = f"no documents found (searched as: {' | '.join(forms)})"  # CHANGE (2026-11-01)
        return None

    step = time.time()
    chunk_doc_ids, chunk_ids, embeddings = get_chunks_for_doc_ids(doc_ids)
    print(f"[{now()}] {keyword}: {len(chunk_ids):,} chunks read ({time.time() - step:.1f}s)")
    if len(chunk_ids) == 0:
        print(f"[{now()}] {keyword}: no chunk embeddings found for the {len(doc_ids):,} matched documents")
        NO_RESULT["reason"] = "no chunk embeddings found"
        return None

    step = time.time()
    # CHANGE (2026-11-01): 50 or fewer abstracts are all used, no clustering (see select_first_keyword_chunks).
    if len(doc_ids) <= ABSTRACTS_PER_KEYWORD:
        tokenizer, _ = get_tokenizer_and_encoder()
        representatives_df = select_first_keyword_chunks(forms, doc_ids, chunk_doc_ids, chunk_ids, tokenizer)
        print(f"[{now()}] {keyword}: {len(representatives_df)} abstracts used, clustering skipped ({time.time() - step:.1f}s)")
    else:
        k = choose_k(len(doc_ids))
        representatives_df, k = cluster_chunks_and_select_representatives(chunk_doc_ids, chunk_ids, embeddings, k)
        print(f"[{now()}] {keyword}: {len(representatives_df)} clusters selected ({time.time() - step:.1f}s)")

    # CHANGE (2026-10-14): abstracts are fetched only for the winning
    # documents (at most k), not for every matched abstract.
    step = time.time()
    abstracts_df = get_abstracts_for_doc_ids(representatives_df["doc_id"])
    n_winners = len(representatives_df)
    representatives_df = representatives_df.merge(abstracts_df, on="doc_id", how="left")
    if len(representatives_df) != n_winners:
        raise RuntimeError(f"Abstract lookup for '{keyword}' changed the number of representatives ({n_winners} to {len(representatives_df)}).")
    print(f"[{now()}] {keyword}: abstracts of {abstracts_df['doc_id'].nunique()} winning documents loaded ({time.time() - step:.1f}s)")

    # CHANGE (2026-10-14): loaded once per run, see get_tokenizer_and_encoder.
    step = time.time()
    tokenizer, encoder_model = get_tokenizer_and_encoder()

    chunk_text_lookup = build_chunk_text_lookup(representatives_df, abstracts_df, tokenizer)
    representatives_df = representatives_df.copy()
    representatives_df["chunk_text"] = representatives_df.apply(
        lambda row: chunk_text_lookup.get((row["doc_id"], row["chunk_id"]), ""),
        axis=1,
    )

    representatives_df = score_chunk_text_against_stored_embeddings(representatives_df, embeddings, encoder_model)
    n_verified = int((representatives_df["embedding_verification_score"] >= SIMILARITY_WARNING_THRESHOLD).sum())
    print(f"[{now()}] {keyword}: {n_verified} of {len(representatives_df)} chunks verified ({time.time() - step:.1f}s)")

    # CHANGE (2026-10-14): the large per keyword arrays are released here,
    # so nothing from this keyword stays in memory while the next one runs.
    del embeddings, chunk_doc_ids, chunk_ids
    gc.collect()

    representatives_df = representatives_df[OUTPUT_COLUMNS]

    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, f"clusters_{keyword}.csv")
    representatives_df.to_csv(out_path, index=False)

    return representatives_df


def main():
    """Run build_representatives_csv for every keyword in KEYWORDS."""
    for keyword in KEYWORDS:
        keyword_start = time.time()
        build_representatives_csv(keyword)
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: done, total {time.time() - keyword_start:.1f}s")


if __name__ == "__main__":
    main()