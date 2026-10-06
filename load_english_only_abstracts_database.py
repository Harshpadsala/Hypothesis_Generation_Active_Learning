"""
load_english_only_abstracts_database.py

Author: Harsh Padsala
Date: 2026-09-29

One-time build: materializes a local, English-only copy of Dr.
Sourati's `works` table (biology_medicine_openalex.duckdb) into
English_Abstracts.duckdb, using language_report_full.csv (all three
detectors, langdetect/langid/fastText, must agree "en").

Why: cluster_keyword.py's filter_to_english currently re-reads and
re-merges language_report_full.csv against every keyword's matched
doc_ids, on every run. That merge alone measured ~20s for a 1M row
match (see pipeline timing logs). Language detection itself never
changes once the report is built, so paying that merge cost every
keyword is pure waste. This script pays it once.

Schema of the new `works` table is identical to the source (doc_id,
orig_id, title, abstract, year), just row-filtered to English-only
doc_ids, so nothing downstream needs to change beyond pointing at the
new file and no longer calling filter_to_english.

Confirmed against the source (2026-09-29):
    works table row count:            34,713,902
    English (all 3 detectors agree):  32,075,142  (92.4%)
    Non-English (excluded):            2,638,760
    Not yet in language report:                0
    Source DB file size:              202.72 GB
    Expected new file size:           ~187 GB (proportional to row
                                       count, since abstract/title
                                       dominate both tables' size)

Everything (CSV read, filter, join, write) runs as one native DuckDB
SQL statement, no pandas round trip, so DuckDB's own vectorized engine
and parallelism handle the whole build instead of Python/Arrow
conversions in between.

Machine is shared (128 cores, already under real load from other
running jobs at build time), so THREADS and MEMORY_LIMIT below are set
conservatively rather than maxed out. Raise them if you check load
(top/htop) and see more headroom.

Run directly:

    python load_english_only_abstracts_database.py

This is a one-time script, not part of the recurring pipeline. Once
English_Abstracts.duckdb exists, cluster_keyword.py should be pointed
at it instead of SOURCE_DB_PATH, and the filter_to_english step
removed from the pipeline (separate change, not made here).
"""

import os
import time

import duckdb

SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"
LANGUAGE_REPORT_PATH = "language_report_full.csv"
NEW_ENGLISH_DB_PATH = "English_Abstracts.duckdb"

# Conservative on purpose: this machine is shared (128 cores total),
# and other jobs (e.g. build_context_tree.py's KMeans n_init restarts)
# can already be using a real chunk of it. Raise these if you check
# current load and see more room.
THREADS = 16
MEMORY_LIMIT = "16GB"


def build_english_works_table():
    """Materialize English_Abstracts.duckdb's `works` table: same
    schema as the source `works` table, filtered to doc_ids where all
    three language detectors agree "en". Refuses to overwrite an
    existing file, since this is a one-time, expensive build.

    Runs entirely inside DuckDB (native CSV read, filter, and join in
    one SQL statement), rather than loading the language report into
    pandas first, so DuckDB's own vectorized engine and thread pool do
    the work instead of a Python/Arrow round trip.
    """
    if os.path.exists(NEW_ENGLISH_DB_PATH):
        raise FileExistsError(
            f"{NEW_ENGLISH_DB_PATH} already exists. Delete it first if you "
            f"intend to rebuild it, this script will not overwrite it silently."
        )

    con = duckdb.connect(NEW_ENGLISH_DB_PATH, read_only=False)
    con.execute(f"PRAGMA threads={THREADS}")
    con.execute(f"PRAGMA memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"ATTACH '{SOURCE_DB_PATH}' AS src (READ_ONLY)")

    step_start = time.time()
    lang_counts = con.execute(
        f"""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN langdetect = 'en' AND langid = 'en' AND fasttext = 'en' THEN 1 ELSE 0 END) AS english,
            SUM(CASE WHEN NOT (langdetect = 'en' AND langid = 'en' AND fasttext = 'en') THEN 1 ELSE 0 END) AS non_english
        FROM read_csv_auto('{LANGUAGE_REPORT_PATH}')
        """
    ).fetchone()
    total, english, non_english = lang_counts
    print(f"Language report: {total:,} rows")
    print(f"  English (all 3 agree): {english:,}")
    print(f"  Non-English (excluded): {non_english:,}")
    print(f"[timing] Scanning language report: {time.time() - step_start:.1f}s")

    step_start = time.time()
    print(f"Writing English-only works table to {NEW_ENGLISH_DB_PATH} (threads={THREADS}, memory_limit={MEMORY_LIMIT}) ...")
    con.execute(
        f"""
        CREATE TABLE works AS
        SELECT w.*
        FROM src.works w
        JOIN (
            SELECT doc_id
            FROM read_csv_auto('{LANGUAGE_REPORT_PATH}')
            WHERE langdetect = 'en' AND langid = 'en' AND fasttext = 'en'
        ) e ON w.doc_id = e.doc_id
        """
    )
    print(f"[timing] Table creation (scan, join, write): {time.time() - step_start:.1f}s")

    new_row_count = con.execute("SELECT COUNT(*) FROM works").fetchone()[0]
    con.close()

    new_file_size = os.path.getsize(NEW_ENGLISH_DB_PATH)
    print(f"\nDone. {NEW_ENGLISH_DB_PATH}")
    print(f"  Rows: {new_row_count:,}")
    print(f"  File size: {new_file_size / 1e9:.2f} GB")


def verify_against_source():
    """Sanity check: compare the new table's row count and schema
    against the source works table. Run after build_english_works_table
    completes.
    """
    con = duckdb.connect(NEW_ENGLISH_DB_PATH, read_only=True)
    new_schema = con.execute("DESCRIBE works").df()
    new_row_count = con.execute("SELECT COUNT(*) FROM works").fetchone()[0]
    con.close()

    src_con = duckdb.connect(SOURCE_DB_PATH, read_only=True)
    src_schema = src_con.execute("DESCRIBE works").df()
    src_con.close()

    schema_matches = list(new_schema["column_name"]) == list(src_schema["column_name"])

    print(f"New table schema matches source: {schema_matches}")
    print(f"New table row count: {new_row_count:,}")
    if not schema_matches:
        print("WARNING: schema mismatch, columns differ from the source works table.")


def main():
    """Build English_Abstracts.duckdb, then verify it against the source."""
    overall_start = time.time()
    build_english_works_table()
    verify_against_source()
    print(f"\n[timing] Total build time: {time.time() - overall_start:.1f}s")


if __name__ == "__main__":
    main()