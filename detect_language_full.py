"""
Run three language detectors (langdetect, langid, fasttext) across every
abstract in the works table, using a multiprocessing pool across CPU cores
to make the full 34.7M-row run feasible. Results are appended to a single
CSV, checkpointed after every chunk so the job is safely resumable.

The has_non_latin_word check from the keyword-scoped version is dropped
here, it over-flagged accented Latin characters and symbols rather than
genuine foreign-script contamination.

Usage:
    python detect_language_full.py
"""

import os
import sys
import time
import logging
import duckdb
import pandas as pd
from multiprocessing import Pool, cpu_count

# ---- Configuration ----
SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"
FASTTEXT_MODEL_PATH = "lid.176.bin"

OUTPUT_CSV = "language_report_full.csv"
CHECKPOINT_PATH = "language_report_full_checkpoint.txt"
LOG_PATH = "language_report_full_log.txt"

CHUNK_SIZE = 50_000
# Leaving a handful of cores free for other users on this shared server.
NUM_WORKERS = min(120, cpu_count())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("detect_language_full")


def format_seconds(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_total_rows(con):
    return con.execute("SELECT COUNT(*) FROM works").fetchone()[0]


def get_chunk(con, last_doc_id, limit):
    """Keyset pagination, same reasoning as embed_abstracts.py: stays fast regardless of how far into the table we are."""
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


def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH) as f:
            return int(f.read().strip())
    return 0


def save_checkpoint(last_doc_id):
    with open(CHECKPOINT_PATH, "w") as f:
        f.write(str(last_doc_id))


# ---- Worker process setup ----
# Each worker process loads its own fastText model once (it can't be shared
# across processes) and fixes langdetect's random seed so results are
# deterministic rather than varying run to run.
_ft_model = None


def _init_worker():
    global _ft_model
    import numpy as np

    # Same fastText/NumPy 2.x compatibility patch as the keyword-scoped
    # version: fastText internally calls np.array(probs, copy=False),
    # which NumPy 2.x rejects. Scoped to this specific call pattern only.
    original_array = np.array

    def patched_array(*args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs.pop("copy")
            return np.asarray(*args, **kwargs)
        return original_array(*args, **kwargs)

    np.array = patched_array

    import fasttext
    fasttext.FastText.eprint = lambda x: None
    _ft_model = fasttext.load_model(FASTTEXT_MODEL_PATH)

    from langdetect import DetectorFactory
    DetectorFactory.seed = 0  # otherwise langdetect's results can vary between runs


def _detect_one(text):
    """Runs in a worker process. Returns (langdetect_result, langid_result, fasttext_result) for one abstract."""
    from langdetect import detect, LangDetectException
    import langid

    try:
        ld_result = detect(text)
    except LangDetectException:
        ld_result = "unknown"

    li_result, _score = langid.classify(text)

    clean_text = text.replace("\n", " ")
    labels, _scores = _ft_model.predict(clean_text)
    ft_result = labels[0].replace("__label__", "")

    return ld_result, li_result, ft_result


def main():
    con = duckdb.connect(SOURCE_DB_PATH, read_only=True)
    total_rows = get_total_rows(con)
    num_chunks = (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE

    last_doc_id = load_checkpoint()
    resuming = last_doc_id > 0
    write_header = not (resuming and os.path.exists(OUTPUT_CSV))

    if resuming:
        logger.info(f"Resuming from doc_id > {last_doc_id}")
    logger.info(
        f"Total rows: {total_rows:,} | chunk size: {CHUNK_SIZE:,} | "
        f"chunks: {num_chunks:,} | workers: {NUM_WORKERS}"
    )

    chunk_durations = []
    rows_done = 0
    if resuming and os.path.exists(OUTPUT_CSV):
        # Cheap row count without loading the whole (potentially huge) CSV into memory.
        with open(OUTPUT_CSV) as f:
            rows_done = sum(1 for _ in f) - 1  # minus header

    with Pool(processes=NUM_WORKERS, initializer=_init_worker) as pool:
        while True:
            chunk_start = time.time()
            chunk_df = get_chunk(con, last_doc_id, CHUNK_SIZE)

            if len(chunk_df) == 0:
                break

            results = pool.map(_detect_one, chunk_df["abstract"].tolist(), chunksize=200)
            langdetect_results, langid_results, fasttext_results = zip(*results)

            result_df = pd.DataFrame({
                "doc_id": chunk_df["doc_id"],
                "langdetect": langdetect_results,
                "langid": langid_results,
                "fasttext": fasttext_results,
            })
            result_df.to_csv(OUTPUT_CSV, mode="a", header=write_header, index=False)
            write_header = False

            last_doc_id = int(chunk_df["doc_id"].max())
            save_checkpoint(last_doc_id)
            rows_done += len(chunk_df)

            chunk_seconds = time.time() - chunk_start
            chunk_durations.append(chunk_seconds)
            rows_per_sec = len(chunk_df) / chunk_seconds if chunk_seconds > 0 else 0
            avg_chunk_seconds = sum(chunk_durations) / len(chunk_durations)
            remaining_rows = total_rows - rows_done
            remaining_chunks = remaining_rows / CHUNK_SIZE
            eta_seconds = remaining_chunks * avg_chunk_seconds

            logger.info(
                f"[{rows_done:,}/{total_rows:,}] "
                f"{len(chunk_df):,} rows in {chunk_seconds:.1f}s "
                f"({rows_per_sec:.1f} rows/s) | "
                f"avg {avg_chunk_seconds:.1f}s/chunk | "
                f"ETA {format_seconds(eta_seconds)}"
            )

    con.close()
    logger.info(f"All chunks complete. Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()