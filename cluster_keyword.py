"""
cluster_keyword.py

Library for keyword based clustering over chunk level embeddings.
This file is a library, not a standalone pipeline step. The actual
per keyword output (with chunk_text and embedding verification added)
is produced by cluster_representatives_with_text.py, which imports
the functions below. The __main__ block here only runs a quick test
against a couple of keywords.

For a given keyword, the pipeline is:
1. Find every abstract containing it as an exact whole word.
2. If the match count exceeds MAX_ABSTRACTS_PER_KEYWORD, sample down
   to that many, so an overly generic term (a common English word
   matching a large fraction of the corpus) can't drive an unbounded
   clustering and memory cost.
3. Retrieve every chunk level embedding belonging to the matched
   abstracts (one abstract can contribute multiple chunks). No
   language filtering step is needed here: abstracts are read from
   English_Abstracts.duckdb, a local table already restricted to
   doc_ids all three language detectors agreed were English (see
   load_english_only_abstracts_database.py).
4. Cluster the chunk embeddings into ABSTRACTS_PER_KEYWORD clusters
   (cosine similarity via L2-normalized, GPU-accelerated FAISS
   KMeans), capped at the number of matched abstracts if fewer.
5. For each cluster, select the chunk closest to the centroid and
   return its full parent abstract as the cluster representative.

Author: Harsh Padsala | Created: 2026-09-28
Updated: 2026-09-30 (explicit FAISS GPU resource release, see CHANGE
below near the end of cluster_chunks_and_select_representatives)
Updated: 2026-10-07 (per step timing and memory checkpoints through
abstract loading, chunk retrieval and clustering, see _checkpoint)
"""

import gc  # CHANGE (2026-09-30): needed for the explicit GPU cleanup below
import time

import duckdb
# CHANGE (FAISS GPU clustering): sklearn's KMeans is no longer used for
# the real clustering step below, kept commented out further down for
# reference. faiss added in its place.
import faiss
import numpy as np
import pandas as pd
import re
from sklearn.preprocessing import normalize
# from sklearn.cluster import KMeans  # CHANGE: old clustering engine, superseded by faiss.Kmeans (GPU)

# CHANGE (English-only DB): was SOURCE_DB_PATH, pointing at Dr.
# Sourati's original works table on the shared filesystem. Replaced
# with a local, English-only copy (see
# load_english_only_abstracts_database.py). Every doc_id in here has
# already been confirmed English by all three detectors, so
# get_matching_abstracts no longer needs a separate language check.
# SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"  # CHANGE: old, superseded below
ENGLISH_ABSTRACTS_DB_PATH = "/home/hpadsala/Research/Stage2/English_Abstracts.duckdb"
CHUNK_EMBEDDINGS_DB_PATH = "chunk_embeddings.duckdb"
CHUNK_EMBEDDINGS_TABLE = "chunk_embeddings"
LANGUAGE_REPORT_PATH = "language_report_full.csv"  # CHANGE: only used by the now-legacy filter_to_english below

ABSTRACTS_PER_KEYWORD = 50

# Hard cap on matched abstracts fed into clustering. A generic term
# (e.g. "disease", matching millions of rows) would otherwise pull an
# unbounded number of chunk embeddings into memory in
# get_chunks_for_abstracts, which can exhaust available RAM well
# before clustering even starts.
MAX_ABSTRACTS_PER_KEYWORD = 1_000_000

# Keywords used only when this file is run directly, to sanity check
# the functions below. Not the real pipeline entrypoint, edit freely.
TEST_KEYWORDS = ["endometriosis", "asthma"]


def _rss_gb():
    """Current resident memory of this process in GiB, read from /proc (Linux only); nan if unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 ** 2  # kB -> GiB
    except OSError:
        pass
    return float("nan")


def _checkpoint(label, start, **info):
    """Print one checkpoint line: step label, seconds since `start`, process RSS, and any extra key=value info."""
    extras = "".join(f" | {k}={v}" for k, v in info.items())
    print(f"  [checkpoint] {label}: {time.time() - start:.1f}s | RSS {_rss_gb():.1f} GiB{extras}")


def get_matching_abstracts(keyword, max_abstracts=MAX_ABSTRACTS_PER_KEYWORD):
    """
    Return doc_id and abstract text for every abstract containing
    `keyword` as an exact whole word (case insensitive), capped at
    `max_abstracts`.

    doc_ids are fetched first, without abstract text, so the match
    count is known cheaply before deciding whether to sample; the
    expensive part (pulling full abstract text, and later joining to
    chunk embeddings) only ever touches at most `max_abstracts` rows.

    Parameters
    ----------
    keyword : str
    max_abstracts : int
        If more than this many abstracts match, a random subset of
        this size is used instead (fixed seed, reproducible).

    Returns
    -------
    pandas.DataFrame
        Columns: doc_id, abstract.
    """
    func_start = time.time()
    step = time.time()
    # CHANGE: was duckdb.connect(SOURCE_DB_PATH, read_only=True)
    con = duckdb.connect(ENGLISH_ABSTRACTS_DB_PATH, read_only=True)
    pattern = rf"\b{re.escape(keyword)}\b"
    _checkpoint("[abstract loading] connect", step)

    # CHANGE (2026-10-07): execute and DataFrame conversion timed separately.
    # Was: matching_ids_df = con.execute(<regex query>, [pattern]).df()
    step = time.time()
    con.execute(
        "SELECT doc_id FROM works WHERE regexp_matches(abstract, ?, 'i')",
        [pattern],
    )
    _checkpoint("[abstract loading] regex scan over works (query execute)", step)
    step = time.time()
    matching_ids_df = con.df()
    _checkpoint("[abstract loading] doc_ids to DataFrame", step, rows=f"{len(matching_ids_df):,}")

    match_count = len(matching_ids_df)
    if match_count > max_abstracts:
        print(
            f"'{keyword}' matched {match_count:,} abstracts, exceeding the "
            f"{max_abstracts:,} cap; sampling down."
        )
        step = time.time()
        matching_ids_df = matching_ids_df.sample(n=max_abstracts, random_state=42)
        _checkpoint("[abstract loading] sample down to cap", step, rows=f"{len(matching_ids_df):,}")

    # CHANGE (2026-10-07): same split as above. Was: matches_df = con.execute(<join query>).df()
    step = time.time()
    con.register("matching_ids", matching_ids_df)
    con.execute(
        """
        SELECT w.doc_id, w.abstract
        FROM matching_ids m
        JOIN works w ON m.doc_id = w.doc_id
        """
    )
    _checkpoint("[abstract loading] join doc_ids to abstract text (query execute)", step)
    step = time.time()
    matches_df = con.df()
    _checkpoint("[abstract loading] abstracts to DataFrame", step, rows=f"{len(matches_df):,}")

    con.close()
    _checkpoint("[abstract loading] TOTAL", func_start)
    return matches_df


def get_chunks_for_abstracts(matches_df):
    """
    Return every chunk level embedding for the given set of doc_ids.
    One abstract can contribute multiple rows, one per chunk.

    Parameters
    ----------
    matches_df : pandas.DataFrame
        Must contain a doc_id column.

    Returns
    -------
    pandas.DataFrame
        Columns: doc_id, chunk_id, embedding.
    """
    func_start = time.time()
    step = time.time()
    con = duckdb.connect(read_only=False)
    con.execute(f"ATTACH '{CHUNK_EMBEDDINGS_DB_PATH}' AS emb (READ_ONLY)")
    _checkpoint("[clustering & selection] chunk retrieval: connect + attach chunk_embeddings.duckdb", step)

    # Registered as its own view and joined, rather than filtering and
    # joining in one query, so the query planner treats this small
    # matched set as the build side of the join instead of scanning
    # the full chunk embeddings table.
    step = time.time()
    con.register("matched_docs", matches_df[["doc_id"]])
    _checkpoint("[clustering & selection] chunk retrieval: register matched doc_ids", step, doc_ids=f"{len(matches_df):,}")

    # CHANGE (2026-10-07): query execution and DataFrame conversion timed
    # separately. Was:
    # chunks_df = con.execute(<join query>).df()
    step = time.time()
    con.execute(
        f"""
        SELECT c.doc_id, c.chunk_id, c.embedding
        FROM matched_docs m
        JOIN emb.{CHUNK_EMBEDDINGS_TABLE} c ON m.doc_id = c.doc_id
        """
    )
    _checkpoint("[clustering & selection] chunk retrieval: join against chunk_embeddings (query execute)", step)
    step = time.time()
    chunks_df = con.df()
    _checkpoint("[clustering & selection] chunk retrieval: result to DataFrame (embedding lists)", step, rows=f"{len(chunks_df):,}")

    con.close()
    _checkpoint("[clustering & selection] chunk retrieval: TOTAL", func_start)
    return chunks_df


# CHANGE: this function is no longer called anywhere (previously called
# from both cluster_keyword.py's own __main__ test block and from
# build_cluster_representatives.py's build_representatives_csv). Kept
# below, unused, purely as reference.
def filter_to_english(matches_df):
    """
    LEGACY, no longer called anywhere in the pipeline. Kept for
    reference only, since get_matching_abstracts now reads from
    English_Abstracts.duckdb (see load_english_only_abstracts_database.py),
    where every row has already been confirmed English by all three
    detectors. Calling this against that database would just re-verify
    what's already guaranteed and cost the CSV merge again for nothing.

    Keep only abstracts where all three language detectors (langdetect,
    langid, fastText) agree the language is English. doc_ids missing
    from the language report (not yet processed) are excluded.

    Parameters
    ----------
    matches_df : pandas.DataFrame
        Must contain doc_id and abstract columns.

    Returns
    -------
    pandas.DataFrame
        Columns: doc_id, abstract. Only the English-agreed subset.
    """
    lang_df = pd.read_csv(LANGUAGE_REPORT_PATH)
    merged = matches_df.merge(lang_df, on="doc_id", how="inner")

    is_english = (
        (merged["langdetect"] == "en")
        & (merged["langid"] == "en")
        & (merged["fasttext"] == "en")
    )

    english_count = int(is_english.sum())
    non_english_count = int((~is_english).sum())
    unchecked_count = len(matches_df) - len(merged)
    print(
        f"Language filter: {english_count:,} English | {non_english_count:,} non-English (excluded) | "
        f"{unchecked_count:,} not yet in language report (excluded)"
    )

    return merged[is_english][["doc_id", "abstract"]].reset_index(drop=True)


def choose_k(n_abstracts):
    """
    Return the number of clusters to form for this keyword.

    Parameters
    ----------
    n_abstracts : int

    Returns
    -------
    int
        ABSTRACTS_PER_KEYWORD, or n_abstracts if fewer abstracts matched.
    """
    return min(ABSTRACTS_PER_KEYWORD, n_abstracts)


def cluster_chunks_and_select_representatives(chunks_df, matches_df, k):
    """
    Cluster chunk embeddings into k clusters and select one
    representative per cluster: the chunk closest to its centroid,
    reported as its full parent abstract.

    Embeddings are L2-normalized before clustering. Clustering itself
    runs on GPU via faiss.Kmeans with spherical=True, which
    re-normalizes centroids to unit length each iteration, so this
    stays true cosine-based clustering on the unit-length vectors,
    the same logic as the previous sklearn KMeans-on-normalized-vectors
    approach, just executed on GPU instead of CPU.

    Parameters
    ----------
    chunks_df : pandas.DataFrame
        One row per chunk, columns doc_id, chunk_id, embedding
        (embedding is a 384-element list of floats per row).
    matches_df : pandas.DataFrame
        One row per matched abstract, columns doc_id, abstract. Used to
        look up the full abstract text for each cluster's winning chunk.
    k : int
        Number of clusters to form.

    Returns
    -------
    representatives_df : pandas.DataFrame
        One row per cluster, columns cluster_id, cluster_size_chunks,
        doc_id, chunk_id, distance_to_centroid, abstract.
    k : int
        Same value passed in, returned so the caller doesn't need to
        track it separately.
    """
    func_start = time.time()

    # Stack the per-row embedding lists into one (n_chunks, dim) matrix.
    step = time.time()
    raw_embeddings = np.vstack(chunks_df["embedding"].apply(np.array).values)
    _checkpoint("[clustering & selection] stack embeddings (apply np.array + vstack)", step, shape=raw_embeddings.shape)

    # Scale every row to unit length. On unit-length vectors, smaller
    # Euclidean distance corresponds to higher cosine similarity, so
    # this is how cosine-based clustering is achieved below.
    step = time.time()
    embeddings = normalize(raw_embeddings)
    _checkpoint("[clustering & selection] L2 normalize", step)

    # nredo kept equal to sklearn's previous n_init, so this stays the
    # same number of independent full restarts (best one kept), just
    # run on GPU. niter=20 is FAISS's per-restart iteration cap.
    n_init = 10 if k < 100 else 3

    # ------------------------------------------------------------------
    # CHANGE (FAISS GPU clustering): everything from here to the matching
    # "CHANGE end" comment replaces the old sklearn CPU KMeans block.
    # Old block kept commented out just below for reference.
    # ------------------------------------------------------------------
    kmeans_start = time.time()
    step = time.time()
    faiss_kmeans = faiss.Kmeans(
        d=embeddings.shape[1], k=k, niter=20, nredo=n_init,
        gpu=True, spherical=True, seed=42,
    )
    _checkpoint("[clustering & selection] faiss.Kmeans init (GPU setup)", step)
    step = time.time()
    faiss_kmeans.train(embeddings)
    _checkpoint("[clustering & selection] faiss train", step)
    step = time.time()
    squared_distances, assignments = faiss_kmeans.index.search(embeddings, 1)
    _checkpoint("[clustering & selection] faiss assign all chunks (search)", step)
    cluster_labels = assignments.reshape(-1)  # cluster_labels[i] -> cluster of chunks_df.iloc[i]
    # index.search returns squared L2 distance; sqrt to get true L2,
    # matching what sklearn's np.linalg.norm produced before.
    all_distances = np.sqrt(squared_distances.reshape(-1))
    print(f"k-means (k={k}, on {len(chunks_df):,} chunks, nredo={n_init}, GPU) finished in {time.time() - kmeans_start:.1f}s")

    # CHANGE (2026-09-30): faiss.Kmeans(gpu=True) allocates a fresh
    # StandardGpuResources() object internally on every call (i.e. once
    # per keyword). It was never being explicitly freed, so across a
    # long-running build_context_tree.py process (many keywords in one
    # process) GPU memory could fragment/accumulate faster than Python's
    # garbage collector got around to reclaiming it. This showed up as
    # a "cudaMalloc error out of memory" crash inside faiss.Kmeans's own
    # setup call (StandardGpuResources.cpp, alloc fail type
    # TemporaryMemoryBuffer) for later, large keywords (e.g. 'systems',
    # 'expression', both at the full MAX_ABSTRACTS_PER_KEYWORD cap),
    # even though each crash recovered cleanly on a fresh process
    # restart, consistent with accumulated fragmentation rather than a
    # single keyword genuinely needing more memory than the GPU has.
    #
    # Fix: once the numpy data we actually need (cluster_labels,
    # all_distances) has been pulled out above, drop the faiss_kmeans
    # object (which holds the GPU index and its GPU resources) and force
    # garbage collection immediately, rather than letting it linger
    # until Python's GC gets to it on its own schedule.
    step = time.time()
    del faiss_kmeans
    gc.collect()
    _checkpoint("[clustering & selection] release FAISS GPU resources", step)
    # ------------------------------------------------------------------
    # CHANGE end. Old sklearn block, no longer run:
    #
    # kmeans_start = time.time()
    # kmeans = KMeans(n_clusters=k, random_state=42, n_init=n_init)
    # cluster_labels = kmeans.fit_predict(embeddings)  # cluster_labels[i] -> cluster of chunks_df.iloc[i]
    # print(f"k-means (k={k}, on {len(chunks_df):,} chunks, n_init={n_init}) finished in {time.time() - kmeans_start:.1f}s")
    #
    # (per-cluster centroid distance was then computed as:)
    # centroid = kmeans.cluster_centers_[cluster_id]
    # distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
    # ------------------------------------------------------------------

    step = time.time()
    representatives = []
    for cluster_id in range(k):
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        # CHANGE: was cluster_embeddings = embeddings[cluster_indices]; centroid = kmeans.cluster_centers_[cluster_id]
        # then distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        distances = all_distances[cluster_indices]
        closest_local_idx = np.argmin(distances)
        closest_global_idx = cluster_indices[closest_local_idx]  # map back to chunks_df row index

        rep_chunk_row = chunks_df.iloc[closest_global_idx]

        # The representative is reported as the full abstract, not just
        # the winning chunk, so the parent abstract is looked up by doc_id.
        full_abstract = matches_df.loc[
            matches_df["doc_id"] == rep_chunk_row["doc_id"], "abstract"
        ].values[0]

        representatives.append({
            "cluster_id": cluster_id,
            "cluster_size_chunks": len(cluster_indices),
            "doc_id": rep_chunk_row["doc_id"],
            "chunk_id": rep_chunk_row["chunk_id"],
            "distance_to_centroid": distances[closest_local_idx],
            "abstract": full_abstract,
        })

    _checkpoint("[clustering & selection] select representatives (per cluster abstract lookup)", step)
    _checkpoint("[clustering & selection] clustering step TOTAL", func_start)
    return pd.DataFrame(representatives), k


def main():
    """
    Quick manual test: run the pipeline end to end for each keyword in
    TEST_KEYWORDS and print a short report. Does not write any output
    file, that is cluster_representatives_with_text.py's job.
    """
    for keyword in TEST_KEYWORDS:
        print(f"\n{'=' * 60}")
        print(f"Searching for '{keyword}'...")
        search_start = time.time()
        matches_df = get_matching_abstracts(keyword)
        print(f"Found {len(matches_df):,} matching abstracts in {time.time() - search_start:.1f}s")

        if len(matches_df) == 0:
            print("No matches found.")
            continue

        # CHANGE: matches_df used to be run through filter_to_english
        # here before chunk retrieval. Removed, matches_df is already
        # English-only (read from ENGLISH_ABSTRACTS_DB_PATH above).
        # matches_df = filter_to_english(matches_df)
        # if len(matches_df) == 0:
        #     print("No English abstracts remain after filtering.")
        #     continue

        print("Retrieving chunk embeddings for matched abstracts...")
        join_start = time.time()
        chunks_df = get_chunks_for_abstracts(matches_df)
        print(f"{len(matches_df):,} abstracts -> {len(chunks_df):,} chunks in {time.time() - join_start:.1f}s")

        k = choose_k(len(matches_df))
        representatives_df, k = cluster_chunks_and_select_representatives(chunks_df, matches_df, k)

        print(f"\nCLUSTERING REPORT: '{keyword}'")
        print(f"English abstracts matched: {len(matches_df):,}")
        print(f"Chunks clustered: {len(chunks_df):,}")
        print(f"Clusters (k): {k} (target {ABSTRACTS_PER_KEYWORD}, capped at abstract count)")
        print(f"Cluster size range (chunks): {representatives_df['cluster_size_chunks'].min()} to {representatives_df['cluster_size_chunks'].max()}")
        print(f"Distinct representative abstracts: {representatives_df['doc_id'].nunique()} / {k} clusters")


if __name__ == "__main__":
    main()