"""
Generate sentence embeddings for all abstracts in the OpenAlex works table
and store them in a separate DuckDB table (doc_id, embedding).

Approach:
- Abstracts longer than the model's token limit are split into
  non-overlapping token windows, each window is embedded separately,
  and the resulting window embeddings are averaged into one embedding
  per abstract.
- Processing happens in row-id chunks. Each completed chunk is written
  to its own Parquet file. This keeps memory bounded and lets the job
  be safely resumed if interrupted, since already-written chunks are
  skipped on rerun.
- After all chunks are written, a final step loads all Parquet files
  into a single DuckDB table.

Usage:
    python embed_abstracts.py            # runs the embedding job
    python embed_abstracts.py --build    # combines finished chunks into the DuckDB table
"""

import os
import sys
import time
import logging
import duckdb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ---- Configuration ----
# Source database: read-only, never written to.
SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"

# All output lives in our own folder, never in the source database.
OUTPUT_DIR = "embeddings_output"
OUTPUT_DB_PATH = "abstract_embeddings.duckdb"
LOG_PATH = "embedding_log.txt"

CHUNK_SIZE = 10_000          # rows per chunk / per Parquet file
BATCH_SIZE = 1024            # rows encoded per model.encode() call within a chunk
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_TOKENS = 256             # model's max sequence length a | b | c
EMBEDDING_TABLE_NAME = "abstract_embeddings"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Log to both console and a log file, so progress survives a dropped SSH session if run under tmux.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("embed_abstracts")


def format_seconds(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_total_rows(con):
    """Return the total number of rows in the works table, used to compute how many chunks the full job requires."""
    return con.execute("SELECT COUNT(*) FROM works").fetchone()[0]


def get_chunk(con, last_doc_id, limit):
    """
    Fetch the next batch of rows using keyset pagination: rows with
    doc_id greater than the last one we've already processed. This stays
    fast no matter how far into the table we are. LIMIT/OFFSET, by
    contrast, gets slower as OFFSET grows, since the database has to scan
    past every earlier row on every single call.
    """
    return con.execute(
        """
        SELECT doc_id, abstract
        FROM works
        WHERE doc_id > ?
        ORDER BY doc_id
        LIMIT ?
        """,
        [last_doc_id, limit],
    ).df()


def embed_long_abstracts_batch(model, tokenizer, texts, token_id_lists, max_tokens, batch_size):
    """
    Embed abstracts that exceed max_tokens. Each abstract is split into
    non-overlapping token windows, but instead of calling model.encode()
    once per abstract (slow: thousands of small calls with low GPU
    utilization), every window from every abstract in this group is
    gathered into one list and encoded in a single batched call. Each
    abstract's window embeddings are then averaged back into one vector.
    """
    all_window_texts = []
    windows_per_abstract = []

    for ids in token_id_lists:
        windows = [ids[i:i + max_tokens] for i in range(0, len(ids), max_tokens)]
        windows_per_abstract.append(len(windows))
        all_window_texts.extend(tokenizer.decode(w) for w in windows)

    all_window_embeddings = model.encode(
        all_window_texts, batch_size=batch_size, show_progress_bar=False
    )

    results = []
    cursor = 0
    for n in windows_per_abstract:
        results.append(np.mean(all_window_embeddings[cursor:cursor + n], axis=0))
        cursor += n
    return results


def process_chunk(model, tokenizer, chunk_df, max_tokens, batch_size):
    """
    Embed all abstracts in a chunk. Short abstracts (the common case) are
    batch-encoded together; abstracts needing windowing have all their
    windows gathered across the whole chunk and batch-encoded together
    too, rather than one abstract at a time.
    """
    doc_ids = chunk_df["doc_id"].tolist()
    abstracts = chunk_df["abstract"].tolist()

    # Batch-tokenize all abstracts in one call (fast tokenizers batch this
    # internally) instead of looping tokenizer.encode() per abstract, which
    # was the main bottleneck: it left the GPU mostly idle waiting on
    # single-threaded Python-side tokenization.
    batch_encoding = tokenizer(abstracts, add_special_tokens=False)
    token_lengths = [len(ids) for ids in batch_encoding["input_ids"]]

    # Abstracts that fit within the model's limit go through the fast,
    # single-pass batch path. Abstracts that don't get windowed instead.
    short_idx = [i for i, n in enumerate(token_lengths) if n <= max_tokens]
    long_idx = [i for i, n in enumerate(token_lengths) if n > max_tokens]

    embeddings = [None] * len(abstracts)  # filled in by index below, order matches chunk_df

    if short_idx:
        short_texts = [abstracts[i] for i in short_idx]
        short_embeddings = model.encode(
            short_texts, batch_size=batch_size, show_progress_bar=False
        )
        for i, emb in zip(short_idx, short_embeddings):
            embeddings[i] = emb

    if long_idx:
        long_texts = [abstracts[i] for i in long_idx]
        long_token_ids = [batch_encoding["input_ids"][i] for i in long_idx]
        long_embeddings = embed_long_abstracts_batch(
            model, tokenizer, long_texts, long_token_ids, max_tokens, batch_size
        )
        for i, emb in zip(long_idx, long_embeddings):
            embeddings[i] = emb

    return pd.DataFrame({
        "doc_id": doc_ids,
        "embedding": [emb.tolist() for emb in embeddings],  # store as plain lists for Parquet/DuckDB compatibility
    })


def run_embedding_job():
    """
    Main entry point for the embedding job.

    Connects to the source database read-only, figures out how many
    10,000-row chunks the full table requires, then processes chunks one
    at a time: read the chunk, embed it, write it to its own Parquet
    file. Already-completed chunks (detected by their Parquet file
    already existing on disk) are skipped, which is what makes the job
    safely resumable after an interruption.
    """
    con = duckdb.connect(SOURCE_DB_PATH, read_only=True)
    total_rows = get_total_rows(con)
    num_chunks = (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE

    logger.info(
        f"Total rows: {total_rows:,} | chunk size: {CHUNK_SIZE:,} | chunks: {num_chunks:,}"
    )

    model = SentenceTransformer(MODEL_NAME, device="cuda")
    tokenizer = model.tokenizer

    chunk_durations = []  # tracks seconds per completed chunk, used to compute a running ETA
    last_doc_id = 0  # doc_id is a gapless sequential integer starting at 1

    for chunk_idx in range(num_chunks):
        out_path = os.path.join(OUTPUT_DIR, f"embeddings_chunk_{chunk_idx:05d}.parquet")

        if os.path.exists(out_path):
            # Read just the doc_id column back out so last_doc_id stays
            # correct even when resuming a job that already finished
            # several chunks.
            existing = pd.read_parquet(out_path, columns=["doc_id"])
            last_doc_id = int(existing["doc_id"].max())
            logger.info(f"[{chunk_idx + 1}/{num_chunks}] already done, skipping")
            continue

        chunk_start = time.time()

        # Stage 1: read the next 10,000 rows from the source database
        read_start = time.time()
        chunk_df = get_chunk(con, last_doc_id, CHUNK_SIZE)
        read_seconds = time.time() - read_start

        # Stage 2: tokenize and embed every abstract in the chunk
        encode_start = time.time()
        result_df = process_chunk(model, tokenizer, chunk_df, MAX_TOKENS, BATCH_SIZE)
        encode_seconds = time.time() - encode_start

        # Stage 3: persist this chunk's embeddings to disk
        write_start = time.time()
        result_df.to_parquet(out_path, index=False)
        write_seconds = time.time() - write_start

        last_doc_id = int(chunk_df["doc_id"].max())

        chunk_seconds = time.time() - chunk_start
        chunk_durations.append(chunk_seconds)
        rows_per_sec = len(result_df) / chunk_seconds if chunk_seconds > 0 else 0

        # Running average over all completed chunks so far, used to
        # project how long the remaining chunks will take.
        avg_chunk_seconds = sum(chunk_durations) / len(chunk_durations)
        remaining_chunks = num_chunks - (chunk_idx + 1)
        eta_seconds = remaining_chunks * avg_chunk_seconds

        logger.info(
            f"[{chunk_idx + 1}/{num_chunks}] "
            f"{len(result_df):,} rows in {chunk_seconds:.1f}s "
            f"(read {read_seconds:.1f}s | encode {encode_seconds:.1f}s | write {write_seconds:.1f}s) "
            f"({rows_per_sec:.1f} rows/s) | "
            f"avg {avg_chunk_seconds:.1f}s/chunk | "
            f"ETA {format_seconds(eta_seconds)}"
        )

    con.close()
    logger.info("All chunks complete. Run with --build to load results into DuckDB.")


def build_embedding_table():
    """
    Combine all per-chunk Parquet files into a single table in our own
    output database.

    Run this only after run_embedding_job() has finished processing all
    chunks (or whenever you want a snapshot of progress so far, since
    partial results still combine fine). The source database is never
    opened for writing, this only touches our own OUTPUT_DB_PATH file.
    """
    con = duckdb.connect(OUTPUT_DB_PATH, read_only=False)
    con.execute(f"""
        CREATE OR REPLACE TABLE {EMBEDDING_TABLE_NAME} AS
        SELECT * FROM read_parquet('{OUTPUT_DIR}/embeddings_chunk_*.parquet')
    """)
    row_count = con.execute(f"SELECT COUNT(*) FROM {EMBEDDING_TABLE_NAME}").fetchone()[0]
    print(f"Created table '{EMBEDDING_TABLE_NAME}' with {row_count:,} rows")
    con.close()


if __name__ == "__main__":
    # --build only combines already-finished Parquet chunks into the output
    # DuckDB table; it does not run any embedding itself.
    if "--build" in sys.argv:
        build_embedding_table()
    else:
        run_embedding_job()