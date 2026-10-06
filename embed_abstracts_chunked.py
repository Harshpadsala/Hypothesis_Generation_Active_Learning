"""
Generate sentence embeddings for every abstract in the OpenAlex works
table, using sentence-aware overlapping chunking instead of raw token
windows, and storing ONE EMBEDDING PER CHUNK (not one averaged embedding
per abstract) in a separate DuckDB table.

Approach:
- Each abstract is split into sentences (NLTK punkt).
- Sentences are grouped into chunks that stay under the model's token
  limit, never splitting a sentence mid-way. Consecutive chunks share a
  1-sentence overlap, so a sentence sitting near a boundary isn't lost
  from either side.
- If the overlap sentence plus the next new sentence would still exceed
  the token limit, the overlap is dropped for that one transition only.
- If a single sentence alone exceeds the token limit (rare), it falls
  back to raw token splitting for just that sentence.
- Every resulting chunk is already guaranteed to fit under the token
  limit, so there's no separate short/long path at embedding time, all
  chunks in a batch are encoded the same way.
- A single abstract can now produce multiple rows (one per chunk), not
  one. Downstream clustering (not part of this script) will operate on
  these chunk-level embeddings directly.

This is a chunking/embedding-only script: no clustering here.

Processing happens in row-id chunks of abstracts (read from the source
table), with progress checkpointed after every read-chunk so the job is
safely resumable if interrupted.

Usage:
    python embed_abstracts_chunked.py            # runs the embedding job
    python embed_abstracts_chunked.py --build    # combines finished Parquet files into the DuckDB table
"""

import os
import sys
import time
import logging
import duckdb
import pandas as pd
from nltk.tokenize import sent_tokenize        # NLTK sentence splitter
from sentence_transformers import SentenceTransformer  # model + tokenizer + pooling

# ---- Configuration ----

# Source DB: read-only, belongs to Dr. Sourati's lab, never write here
SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"

# Our own output locations
OUTPUT_DIR = "chunk_embeddings_output"          # per-batch Parquet files
OUTPUT_DB_PATH = "chunk_embeddings.duckdb"       # final consolidated DB
LOG_PATH = "chunk_embedding_log.txt"

READ_CHUNK_SIZE = 10_000     # abstracts pulled from source DB per loop iteration / per Parquet file
BATCH_SIZE = 1024            # chunk texts per model.encode() GPU call
MODEL_NAME = "all-MiniLM-L6-v2"   # small general-purpose sentence embedder, not BERT/Phi used elsewhere
MAX_TOKENS = 256             # model's max sequence length, enforced ourselves during chunking
OVERLAP_SENTENCES = 1        # trailing sentences repeated at the start of the next chunk
EMBEDDING_TABLE_NAME = "chunk_embeddings"
EMPTY_ABSTRACTS_LOG = "empty_abstracts_skipped.txt"  # doc_ids with zero sentences, tracked not silently dropped

os.makedirs(OUTPUT_DIR, exist_ok=True)

# log to file (survives after session ends) and stdout (live progress)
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
    """Converts to HH:MM:SS for ETA logging."""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_total_rows(con):
    """Return the total number of abstracts in the works table, used to estimate progress."""
    return con.execute("SELECT COUNT(*) FROM works").fetchone()[0]


def get_chunk(con, last_doc_id, limit):
    """
    Fetch the next batch of abstracts using keyset pagination: rows with
    doc_id greater than the last one we've already processed. This stays
    fast no matter how far into the table we are, unlike LIMIT/OFFSET,
    which gets slower as OFFSET grows.
    """
    # doc_id > last_doc_id instead of LIMIT/OFFSET, stays O(1) at any depth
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


def chunk_sentences_with_overlap(sentences, tokenizer, max_tokens=MAX_TOKENS, overlap_sentences=OVERLAP_SENTENCES):
    """
    Greedily groups WHOLE sentences into chunks under the token limit,
    with a sentence-overlap between consecutive chunks. Never splits a
    sentence mid-way, chunks stop at the last complete sentence that
    still fits. If the overlap sentence(s) plus the next new sentence
    would still exceed the limit, the overlap is dropped for that one
    transition rather than producing an oversized chunk. If a single
    sentence alone exceeds max_tokens (rare), falls back to raw token
    splitting for just that sentence.

    All sentences are batch-tokenized once upfront rather than tokenized
    one at a time, including for overlap length checks, both of which
    were the main slowdowns in earlier versions of this function.
    """
    if not sentences:
        return []  # empty abstract, no chunks

    # batch-tokenize once upfront for speed; special tokens not needed here
    batch_encoding = tokenizer(sentences, add_special_tokens=False)
    sentence_token_ids = batch_encoding["input_ids"]
    sentence_lengths = [len(ids) for ids in sentence_token_ids]

    chunks = []       # finished chunk strings
    current = []       # sentence indices in the in-progress chunk
    current_len = 0     # running token count of the in-progress chunk

    for idx, sent_len in enumerate(sentence_lengths):
        # single sentence too long on its own -> raw token split fallback
        if sent_len > max_tokens:
            if current:
                chunks.append(" ".join(sentences[i] for i in current))
                current, current_len = [], 0

            token_ids = sentence_token_ids[idx]
            for i in range(0, len(token_ids), max_tokens):
                sub_ids = token_ids[i:i + max_tokens]
                chunks.append(tokenizer.decode(sub_ids))
            continue

        # adding this sentence would overflow -> close current chunk
        if current_len + sent_len > max_tokens and current:
            chunks.append(" ".join(sentences[i] for i in current))

            # start next chunk with overlap sentences from the one just closed
            overlap = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current = overlap.copy()
            current_len = sum(sentence_lengths[i] for i in current)

            # overlap + next sentence still too big -> drop overlap this one time (bugfix)
            if current_len + sent_len > max_tokens:
                current, current_len = [], 0

        current.append(idx)
        current_len += sent_len

    if current:
        chunks.append(" ".join(sentences[i] for i in current))  # flush final chunk

    return chunks


def process_abstracts_into_chunks(chunk_df, tokenizer):
    """
    Runs sentence-based chunking across every abstract in this batch,
    producing one row per resulting chunk (doc_id, chunk_id, chunk_text).
    A single doc_id can appear multiple times if its abstract needed
    more than one chunk. Abstracts that tokenize to zero sentences
    (empty or near-empty text) produce zero rows, i.e. they're silently
    absent from the output, tracked via the returned empty_doc_ids list
    so that isn't invisible.
    """
    rows = []
    empty_doc_ids = []

    for _, row in chunk_df.iterrows():  # per-abstract, doesn't vectorize
        sentences = sent_tokenize(row["abstract"])
        text_chunks = chunk_sentences_with_overlap(sentences, tokenizer)

        if not text_chunks:
            empty_doc_ids.append(row["doc_id"])  # track skipped, don't silently drop
            continue

        for chunk_id, chunk_text in enumerate(text_chunks):  # chunk_id = position within abstract
            rows.append({
                "doc_id": row["doc_id"],
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
            })

    return pd.DataFrame(rows, columns=["doc_id", "chunk_id", "chunk_text"]), empty_doc_ids


def embed_chunks(model, chunks_df, batch_size):
    """
    Embeds every chunk in one batched call. Every chunk produced by
    process_abstracts_into_chunks() is already guaranteed to fit under
    the token limit, so there's no separate short/long path needed here,
    unlike the previous token-windowed version of this script.
    """
    embeddings = model.encode(
        chunks_df["chunk_text"].tolist(), batch_size=batch_size, show_progress_bar=False
    )

    chunks_df = chunks_df.copy()  # avoid mutating caller's df
    chunks_df["embedding"] = [emb.tolist() for emb in embeddings]  # numpy -> list for parquet

    return chunks_df[["doc_id", "chunk_id", "embedding"]]  # chunk_text dropped, not persisted


def run_embedding_job():
    """
    Main entry point. Connects to the source database read-only, reads
    abstracts in batches of READ_CHUNK_SIZE, chunks each abstract by
    sentence, embeds every resulting chunk, and writes the result to its
    own Parquet file. Already-completed batches (detected by their
    Parquet file already existing) are skipped, making the job safely
    resumable after an interruption.
    """
    con = duckdb.connect(SOURCE_DB_PATH, read_only=True)  # never write to source

    total_rows = get_total_rows(con)
    num_read_chunks = (total_rows + READ_CHUNK_SIZE - 1) // READ_CHUNK_SIZE  # ceiling division

    logger.info(
        f"Total abstracts: {total_rows:,} | read-chunk size: {READ_CHUNK_SIZE:,} | "
        f"read-chunks: {num_read_chunks:,}"
    )

    model = SentenceTransformer(MODEL_NAME, device="cuda")  # load once, not per-batch
    tokenizer = model.tokenizer  # same tokenizer model uses internally, keeps our token counts consistent

    chunk_durations = []
    last_doc_id = 0  # 0 = start from beginning, doc_id is gapless starting at 1

    for read_chunk_idx in range(num_read_chunks):
        out_path = os.path.join(OUTPUT_DIR, f"chunks_{read_chunk_idx:05d}.parquet")

        # resumability: skip batches already done, but still advance the cursor
        if os.path.exists(out_path):
            existing = pd.read_parquet(out_path, columns=["doc_id"])
            last_doc_id = int(existing["doc_id"].max())
            logger.info(f"[{read_chunk_idx + 1}/{num_read_chunks}] already done, skipping")
            continue

        read_chunk_start = time.time()

        # Stage 1: read next batch (keyset pagination)
        read_start = time.time()
        abstracts_df = get_chunk(con, last_doc_id, READ_CHUNK_SIZE)
        read_seconds = time.time() - read_start

        # Stage 2: sentence-chunk each abstract
        chunk_start = time.time()
        text_chunks_df, empty_doc_ids = process_abstracts_into_chunks(abstracts_df, tokenizer)
        chunk_seconds = time.time() - chunk_start

        if empty_doc_ids:
            with open(EMPTY_ABSTRACTS_LOG, "a") as f:  # append, accumulates across resumed runs
                for doc_id in empty_doc_ids:
                    f.write(f"{doc_id}\n")

        # Stage 3: embed all chunks
        encode_start = time.time()
        result_df = embed_chunks(model, text_chunks_df, BATCH_SIZE)
        encode_seconds = time.time() - encode_start

        # Stage 4: write to Parquet
        write_start = time.time()
        result_df.to_parquet(out_path, index=False)  # index=False, no extra row-number column
        write_seconds = time.time() - write_start

        last_doc_id = int(abstracts_df["doc_id"].max())  # advance cursor for next iteration

        # progress / ETA logging
        read_chunk_seconds = time.time() - read_chunk_start
        chunk_durations.append(read_chunk_seconds)
        rows_per_sec = len(abstracts_df) / read_chunk_seconds if read_chunk_seconds > 0 else 0
        avg_seconds = sum(chunk_durations) / len(chunk_durations)
        remaining = num_read_chunks - (read_chunk_idx + 1)
        eta_seconds = remaining * avg_seconds

        logger.info(
            f"[{read_chunk_idx + 1}/{num_read_chunks}] "
            f"{len(abstracts_df):,} abstracts -> {len(result_df):,} chunks "
            f"({len(empty_doc_ids)} empty, skipped) in {read_chunk_seconds:.1f}s "
            f"(read {read_seconds:.1f}s | sentence-chunk {chunk_seconds:.1f}s | "
            f"encode {encode_seconds:.1f}s | write {write_seconds:.1f}s) "
            f"({rows_per_sec:.1f} abstracts/s) | "
            f"avg {avg_seconds:.1f}s/read-chunk | "
            f"ETA {format_seconds(eta_seconds)}"
        )

    con.close()
    logger.info("All read-chunks complete. Run with --build to load results into DuckDB.")


def build_embedding_table(files_per_batch=25):
    """
    Combines all per-batch Parquet files into a single table in our own
    output database (doc_id, chunk_id, embedding).

    Done incrementally, files_per_batch Parquet files at a time, rather
    than one single CREATE TABLE AS SELECT across every file at once.
    A single combined query over ~3,472 files (~65-68M rows) was getting
    OOM-killed even with an explicit memory_limit set, likely because
    DuckDB parallelizes reading across many files simultaneously, each
    thread buffering its own share, multiplying peak memory well past
    any single limit. Processing in small batches bounds memory to
    roughly one batch's worth of data regardless of total corpus size.

    The output table is dropped and rebuilt from scratch each run rather
    than resumed, since this step is fast to redo (pure I/O) and it
    avoids the complexity of tracking which files were already inserted.
    """
    import glob

    parquet_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "chunks_*.parquet")))
    if not parquet_files:
        print(f"No Parquet files found in {OUTPUT_DIR}, nothing to build.")
        return

    con = duckdb.connect(OUTPUT_DB_PATH, read_only=False)
    con.execute("SET memory_limit = '32GB'")
    con.execute("SET threads = 8")  # fewer parallel readers, lower peak memory per batch

    con.execute(f"DROP TABLE IF EXISTS {EMBEDDING_TABLE_NAME}")

    num_batches = (len(parquet_files) + files_per_batch - 1) // files_per_batch
    print(f"Building '{EMBEDDING_TABLE_NAME}' from {len(parquet_files):,} Parquet files "
          f"in {num_batches} batches of {files_per_batch} files each")

    for batch_idx in range(num_batches):
        batch_start = time.time()
        batch_files = parquet_files[batch_idx * files_per_batch: (batch_idx + 1) * files_per_batch]
        file_list_sql = "[" + ", ".join(f"'{f}'" for f in batch_files) + "]"

        if batch_idx == 0:
            con.execute(f"""
                CREATE TABLE {EMBEDDING_TABLE_NAME} AS
                SELECT * FROM read_parquet({file_list_sql})
            """)
        else:
            con.execute(f"""
                INSERT INTO {EMBEDDING_TABLE_NAME}
                SELECT * FROM read_parquet({file_list_sql})
            """)

        row_count_so_far = con.execute(f"SELECT COUNT(*) FROM {EMBEDDING_TABLE_NAME}").fetchone()[0]
        print(f"  batch {batch_idx + 1}/{num_batches}: +{len(batch_files)} files "
              f"in {time.time() - batch_start:.1f}s | total rows so far: {row_count_so_far:,}")

    row_count = con.execute(f"SELECT COUNT(*) FROM {EMBEDDING_TABLE_NAME}").fetchone()[0]
    doc_count = con.execute(f"SELECT COUNT(DISTINCT doc_id) FROM {EMBEDDING_TABLE_NAME}").fetchone()[0]
    print(f"\nCreated table '{EMBEDDING_TABLE_NAME}' with {row_count:,} chunk rows across {doc_count:,} distinct abstracts")
    con.close()


if __name__ == "__main__":
    if "--build" in sys.argv:  # CLI switch: --build consolidates instead of embedding
        build_embedding_table()
    else:
        run_embedding_job()