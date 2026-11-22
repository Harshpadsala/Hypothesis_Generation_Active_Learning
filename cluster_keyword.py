"""
cluster_keyword.py

Library for keyword based clustering over chunk level embeddings.
This file is a library, not a standalone pipeline step. The actual
per keyword output (with chunk_text and embedding verification added)
is produced by build_cluster_representatives.py, which imports
the functions below. The __main__ block here only runs a quick test
against a couple of keywords.

For a given keyword, the pipeline is:
1. Find the doc_id of every abstract containing it as an exact whole
   word, using word_index.duckdb (see build_word_index.py). A single
   plain word is one lookup; a keyword with spaces or punctuation is
   confirmed with the same regex the old scan used. The result matches
   the old regex scan over English_Abstracts.duckdb, apart from a
   handful of documents with the character U+0130 (capital I with a
   dot), which lowercasing treats differently.
2. If the match count exceeds MAX_ABSTRACTS_PER_KEYWORD, sample down
   to that many, so an overly generic term (a common English word
   matching a large fraction of the corpus) can't drive an unbounded
   clustering and memory cost.
3. Read every chunk level embedding belonging to the matched
   abstracts (one abstract can contribute multiple chunks) from the
   english_chunk_embeddings folder (see
   parquet_to_english_numpy_embeddings.py). No language filtering step
   is needed here: that folder only holds chunks of documents that are
   in English_Abstracts.duckdb, a local table already restricted to
   doc_ids all three language detectors agreed were English (see
   load_english_only_abstracts_database.py).
4. Cluster the chunk embeddings into ABSTRACTS_PER_KEYWORD clusters
   (cosine similarity via L2-normalized, GPU-accelerated FAISS
   KMeans), capped at the number of matched abstracts if fewer.
5. For each cluster, select the chunk closest to the centroid. Only
   those winning chunks' parent abstracts are then fetched from
   English_Abstracts.duckdb (get_abstracts_for_doc_ids), not the
   abstracts of every matched document.

Author: Harsh Padsala | Created: 2026-09-28
Updated: 2026-09-30 (explicit FAISS GPU resource release, see CHANGE
below near the end of cluster_chunks_and_select_representatives)
Updated: 2026-10-07 (per step timing and memory checkpoints through
abstract loading, chunk retrieval and clustering)
Updated: 2026-10-14 (word index lookup instead of the regex scan,
chunk embeddings read from english_chunk_embeddings instead of the
chunk_embeddings.duckdb join, abstracts fetched only for the winning
chunks, negative squared distances clipped at zero, PyTorch's cached GPU
memory freed before the FAISS clustering step; see CHANGE comments)
Updated: 2026-10-15 (log output reduced: the per step checkpoint lines
and memory numbers are removed, build_cluster_representatives.py now
prints one timestamped line per step; the _checkpoint function is gone)
Updated: 2026-11-01 (a cluster with no chunks is skipped instead of
crashing in np.argmin; see CHANGE comment in cluster_chunks_and_select_representatives)
Updated: 2026-11-10 (FAISS GPU resources created once and shared by every
keyword instead of new ones per faiss.Kmeans call; the winner of each
cluster is now the chunk closest to the centroid: the search returned
similarities that were used as distances, so the least similar chunk won;
the GPU report line also shows memory held outside PyTorch; see CHANGE
comments in cluster_chunks_and_select_representatives and _gpu_resources)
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
from sklearn.preprocessing import normalize
# from sklearn.cluster import KMeans  # CHANGE: old clustering engine, superseded by faiss.Kmeans (GPU)

# CHANGE (2026-10-14): the keyword lookup and the chunk reader already
# exist in the one time build scripts and are imported from there, so the
# logic lives in one place. Both files must stay in this folder.
from build_word_index import index_doc_ids
from parquet_to_english_numpy_embeddings import load_chunks_for_docs

# CHANGE (English-only DB): was SOURCE_DB_PATH, pointing at Dr.
# Sourati's original works table on the shared filesystem. Replaced
# with a local, English-only copy (see
# load_english_only_abstracts_database.py). Every doc_id in here has
# already been confirmed English by all three detectors, so
# no separate language check is needed.
# SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"  # CHANGE: old, superseded below
ENGLISH_ABSTRACTS_DB_PATH = "/home/hpadsala/Research/Stage2/English_Abstracts.duckdb"
ABSTRACTS_TABLE = "works"  # columns: doc_id, abstract

# CHANGE (2026-10-14): word_index.duckdb (word, doc_id) and the flat numpy
# files of the English chunk embeddings replace the regex scan over
# English_Abstracts.duckdb and the join against chunk_embeddings.duckdb.
WORD_INDEX_DB_PATH = "word_index.duckdb"
EMBEDDINGS_FOLDER = "english_chunk_embeddings"

ABSTRACTS_PER_KEYWORD = 50

# Hard cap on matched abstracts fed into clustering. A generic term
# (e.g. "disease", matching millions of rows) would otherwise pull an
# unbounded number of chunk embeddings into memory in
# get_chunks_for_doc_ids, which can exhaust available RAM well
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


_GPU_RESOURCES = None


def _gpu_resources():
    """
    Return the FAISS GPU resources shared by every clustering call,
    creating them on first use.

    CHANGE (2026-11-10): faiss.Kmeans(gpu=True) created new resources for
    every keyword; see cluster_chunks_and_select_representatives for why
    they are now created once. Created on first use, not at import, so
    importing this file never touches the GPU.
    """
    global _GPU_RESOURCES
    if _GPU_RESOURCES is None:
        _GPU_RESOURCES = faiss.StandardGpuResources()
    return _GPU_RESOURCES


def _free_gpu_cache_and_report():
    """
    Hand PyTorch's cached but unused GPU memory back to the driver and
    print how much GPU memory is free afterwards.

    CHANGE (2026-10-14): in a long build_context_tree.py run the language
    model stays on the GPU, and PyTorch keeps the memory its generations
    used in a cache. faiss.Kmeans then asks the GPU for a 1.5 GiB working
    buffer in one piece, and failed with "cudaMalloc error out of memory"
    on the keyword 'algorithm' after about ten keywords. Freeing the cache
    right before clustering makes that memory available to FAISS. Nothing
    is lost: PyTorch simply asks for the memory again when it needs it.

    This never stops the pipeline: without torch or a GPU it does nothing,
    and if the memory report fails it prints a short note instead.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        print(
            f"[{time.strftime('%H:%M:%S')}] [gpu] before clustering: {free_bytes / 1e9:.1f} GB free of {total_bytes / 1e9:.1f} GB | "
            f"PyTorch holds {torch.cuda.memory_reserved() / 1e9:.1f} GB "
            f"({torch.cuda.memory_allocated() / 1e9:.1f} GB in use) | "
            # CHANGE (2026-11-10): memory held by anything else (FAISS, cuBLAS,
            # the CUDA context, other processes on this GPU), so a buildup can
            # be seen in the console long before it runs out
            f"other {(total_bytes - free_bytes - torch.cuda.memory_reserved()) / 1e9:.1f} GB"
        )
    except Exception as error:
        print(f"[{time.strftime('%H:%M:%S')}] [gpu] could not free or report GPU memory before clustering: {error}")


def get_matching_doc_ids(keyword, max_abstracts=MAX_ABSTRACTS_PER_KEYWORD):
    """
    Return the doc_id of every abstract containing `keyword` as an
    exact whole word (case insensitive), capped at `max_abstracts`.

    CHANGE (2026-10-14): replaces get_matching_abstracts. The regex scan
    over every abstract is now a lookup in word_index.duckdb, and no
    abstract text is loaded here at all: only the winning chunks'
    abstracts are needed later (see get_abstracts_for_doc_ids).

    Parameters
    ----------
    keyword : str
    max_abstracts : int
        If more than this many abstracts match, a random subset of
        this size is used instead (fixed seed, reproducible; the
        index returns the doc_ids sorted, so the same keyword always
        gives the same subset).

    Returns
    -------
    numpy.ndarray
        Sorted doc_ids (int64).
    """
    con = duckdb.connect(WORD_INDEX_DB_PATH, read_only=True)
    con.execute(f"ATTACH '{ENGLISH_ABSTRACTS_DB_PATH}' AS src (READ_ONLY)")

    try:
        doc_ids = index_doc_ids(con, keyword, f"src.{ABSTRACTS_TABLE}")
    finally:
        con.close()

    match_count = len(doc_ids)
    if match_count > max_abstracts:
        print(
            f"[{time.strftime('%H:%M:%S')}] '{keyword}' matched {match_count:,} abstracts, exceeding the "
            f"{max_abstracts:,} cap; sampling down."
        )
        doc_ids = np.sort(pd.Series(doc_ids).sample(n=max_abstracts, random_state=42).to_numpy())

    return doc_ids


def get_chunks_for_doc_ids(doc_ids):
    """
    Return every chunk level embedding for the given doc_ids, read from
    the english_chunk_embeddings folder. One abstract can contribute
    multiple chunks.

    CHANGE (2026-10-14): replaces get_chunks_for_abstracts, which joined
    against chunk_embeddings.duckdb (about 170 seconds per keyword). The
    result is now numpy arrays, not a table holding one Python list per
    embedding, so the old stacking step is no longer needed.

    Parameters
    ----------
    doc_ids : array like of int

    Returns
    -------
    tuple
        (chunk_doc_ids, chunk_ids, embeddings): int64 array, int array and a
        float32 array of shape (n_chunks, dim), ordered by doc_id then chunk_id.
    """
    chunk_doc_ids, chunk_ids, embeddings = load_chunks_for_docs(doc_ids, EMBEDDINGS_FOLDER)
    return chunk_doc_ids, chunk_ids, embeddings


def get_abstracts_for_doc_ids(doc_ids):
    """
    Return doc_id and abstract text for the given doc_ids.

    CHANGE (2026-10-14): replaces the second half of
    get_matching_abstracts. It is now called only for the winning
    chunks' documents (at most one per cluster, so about 50), not for
    every matched abstract (up to 1,000,000).

    Parameters
    ----------
    doc_ids : array like of int
        Duplicates are ignored.

    Returns
    -------
    pandas.DataFrame
        Columns: doc_id, abstract. One row per distinct doc_id found.
    """
    wanted_df = pd.DataFrame({"doc_id": np.unique(np.asarray(doc_ids, dtype=np.int64))})

    con = duckdb.connect(ENGLISH_ABSTRACTS_DB_PATH, read_only=True)
    try:
        con.register("wanted_docs", wanted_df)
        abstracts_df = con.execute(
            f"""
            SELECT w.doc_id, w.abstract
            FROM wanted_docs m
            JOIN {ABSTRACTS_TABLE} w ON m.doc_id = w.doc_id
            """
        ).df()
    finally:
        con.close()

    return abstracts_df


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


def cluster_chunks_and_select_representatives(chunk_doc_ids, chunk_ids, embeddings, k):
    """
    Cluster chunk embeddings into k clusters and select one
    representative per cluster: the chunk closest to its centroid.

    Embeddings are L2-normalized before clustering. Clustering itself
    runs on GPU via faiss.Kmeans with spherical=True, which
    re-normalizes centroids to unit length each iteration, so this
    stays true cosine-based clustering on the unit-length vectors,
    the same logic as the previous sklearn KMeans-on-normalized-vectors
    approach, just executed on GPU instead of CPU.

    CHANGE (2026-10-14): takes the arrays returned by
    get_chunks_for_doc_ids instead of a table of chunks plus a table of
    abstracts. The abstract is no longer attached here (see
    get_abstracts_for_doc_ids); each winner instead carries matrix_row,
    its row number in `embeddings`, so its stored embedding can be
    looked up directly later.

    Parameters
    ----------
    chunk_doc_ids : numpy.ndarray
        doc_id of every chunk, shape (n_chunks,).
    chunk_ids : numpy.ndarray
        chunk_id of every chunk, shape (n_chunks,).
    embeddings : numpy.ndarray
        float32 array of shape (n_chunks, dim). Not modified.
    k : int
        Number of clusters to form.

    Returns
    -------
    representatives_df : pandas.DataFrame
        One row per cluster, columns cluster_id, cluster_size_chunks,
        doc_id, chunk_id, distance_to_centroid, matrix_row.
    k : int
        Same value passed in, returned so the caller doesn't need to
        track it separately.
    """

    # Scale every row to unit length. On unit-length vectors, smaller
    # Euclidean distance corresponds to higher cosine similarity, so
    # this is how cosine-based clustering is achieved below.
    # CHANGE (2026-10-14): normalized in 64 bit exactly as before, then cast
    # to float32 once here. FAISS casts its input to float32 anyway, so the
    # clustering sees the same numbers; this only avoids two extra copies.
    normalized = normalize(embeddings.astype(np.float64))
    unit_embeddings = np.ascontiguousarray(normalized, dtype=np.float32)
    del normalized

    # nredo kept equal to sklearn's previous n_init, so this stays the
    # same number of independent full restarts (best one kept), just
    # run on GPU. niter=20 is FAISS's per-restart iteration cap.
    n_init = 10 if k < 100 else 3

    # ------------------------------------------------------------------
    # CHANGE (FAISS GPU clustering): everything from here to the matching
    # "CHANGE end" comment replaces the old sklearn CPU KMeans block.
    # Old block kept commented out just below for reference.
    # ------------------------------------------------------------------
    _free_gpu_cache_and_report()  # CHANGE (2026-10-14), see the function for why
    # CHANGE (2026-11-10): was faiss.Kmeans(d=..., k=k, niter=20, nredo=n_init,
    # gpu=True, spherical=True, seed=42). faiss.Kmeans(gpu=True) creates new
    # FAISS GPU resources (StandardGpuResources, with a 1.6 GB working buffer)
    # on every call. In the 2026-11-01 prep_drugs run the GPU filled up after
    # about 15 hours (0.1 GB free while PyTorch held only 7.8 GB of 25.4 GB),
    # and FAISS then failed with "alloc fail type TemporaryMemoryBuffer" and
    # finally aborted the process at root 3,036 of 3,755. This is the same
    # clustering faiss.Kmeans runs internally (Clustering on a flat inner
    # product index, same parameters; tested to give identical labels), but on
    # one set of GPU resources created once and reused for every keyword.
    d = unit_embeddings.shape[1]
    params = faiss.ClusteringParameters()
    params.niter = 20
    params.nredo = n_init
    params.spherical = True
    params.seed = 42
    clustering = faiss.Clustering(d, k, params)
    gpu_index = faiss.GpuIndexFlatIP(_gpu_resources(), d)
    clustering.train(unit_embeddings, gpu_index)  # gpu_index then holds the k centroids
    similarities, assignments = gpu_index.search(unit_embeddings, 1)
    cluster_labels = assignments.reshape(-1)  # cluster_labels[i] -> cluster of chunk row i
    # CHANGE (2026-11-10): was all_distances = np.sqrt(np.maximum(squared_distances, 0)).
    # With spherical=True the index is an inner product index, so search
    # returns the similarity to the centroid (higher = closer), not the
    # squared L2 distance. Taking it as a distance made np.argmin below pick
    # the chunk LEAST similar to its centroid as each cluster's winner.
    # Vectors and centroids have unit length, so the true L2 distance is
    # sqrt(2 - 2 * similarity), matching what sklearn's np.linalg.norm gave
    # before. The clip at zero (CHANGE 2026-10-14) still guards against a tiny
    # negative value from floating point rounding, whose sqrt would be nan.
    all_distances = np.sqrt(np.maximum(2.0 - 2.0 * similarities.reshape(-1), 0))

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
    del clustering, gpu_index  # CHANGE (2026-11-10): was del faiss_kmeans; the shared GPU resources stay
    del unit_embeddings  # CHANGE (2026-10-14): not needed below, frees the 32 bit copy early
    gc.collect()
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

    representatives = []
    for cluster_id in range(k):
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        # CHANGE (2026-11-01): k-means can leave a cluster with no chunks
        # (copolycondensation: 79 chunks, k = 50), and np.argmin of an empty
        # array crashed the whole tree. Such a cluster is skipped, so fewer
        # than k representatives can come back.
        if len(cluster_indices) == 0:
            continue
        # CHANGE: was cluster_embeddings = embeddings[cluster_indices]; centroid = kmeans.cluster_centers_[cluster_id]
        # then distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        distances = all_distances[cluster_indices]
        closest_local_idx = np.argmin(distances)
        closest_global_idx = cluster_indices[closest_local_idx]  # row number of the winning chunk

        representatives.append({
            "cluster_id": cluster_id,
            "cluster_size_chunks": len(cluster_indices),
            "doc_id": int(chunk_doc_ids[closest_global_idx]),
            "chunk_id": int(chunk_ids[closest_global_idx]),
            "distance_to_centroid": distances[closest_local_idx],
            "matrix_row": int(closest_global_idx),
        })

    return pd.DataFrame(representatives), k


def main():
    """
    Quick manual test: run the pipeline end to end for each keyword in
    TEST_KEYWORDS and print a short report. Does not write any output
    file, that is build_cluster_representatives.py's job.
    """
    for keyword in TEST_KEYWORDS:
        print(f"\n{'=' * 60}")
        print(f"Searching for '{keyword}'...")
        search_start = time.time()
        doc_ids = get_matching_doc_ids(keyword)
        print(f"Found {len(doc_ids):,} matching abstracts in {time.time() - search_start:.1f}s")

        if len(doc_ids) == 0:
            print("No matches found.")
            continue

        print("Retrieving chunk embeddings for matched abstracts...")
        join_start = time.time()
        chunk_doc_ids, chunk_ids, embeddings = get_chunks_for_doc_ids(doc_ids)
        print(f"{len(doc_ids):,} abstracts -> {len(chunk_ids):,} chunks in {time.time() - join_start:.1f}s")

        k = choose_k(len(doc_ids))
        representatives_df, k = cluster_chunks_and_select_representatives(chunk_doc_ids, chunk_ids, embeddings, k)

        print(f"\nCLUSTERING REPORT: '{keyword}'")
        print(f"English abstracts matched: {len(doc_ids):,}")
        print(f"Chunks clustered: {len(chunk_ids):,}")
        print(f"Clusters (k): {k} (target {ABSTRACTS_PER_KEYWORD}, capped at abstract count)")
        print(f"Cluster size range (chunks): {representatives_df['cluster_size_chunks'].min()} to {representatives_df['cluster_size_chunks'].max()}")
        print(f"Distinct representative abstracts: {representatives_df['doc_id'].nunique()} / {k} clusters")


if __name__ == "__main__":
    main()