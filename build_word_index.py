"""
build_word_index.py

Builds a word index over English_Abstracts.duckdb so that "which abstracts
contain keyword X" becomes a lookup instead of a regex scan over every
abstract.

The index is one table, word_index(word, doc_id): one row per distinct
(word, doc_id) pair. Words are the lowercase runs of [a-z0-9_] in each
abstract, which is exactly what the regex \\b treats as a word in DuckDB's
RE2 engine. Every word is kept (no stopword removal, no length filter), so
any keyword can be answered.

How a keyword is answered (see index_doc_ids):
    1. A plain single word (covid, infection, rule_of_thumb): one lookup.
    2. Anything with punctuation or spaces inside (covid-19, B-12,
       demo-aba-123, lung cancer): the index finds abstracts containing ALL
       its words, then the same regex used today confirms the exact text on
       that small candidate set only. No match can be lost, because a regex
       match always contains every word of the keyword.
    3. A keyword with no a-z, 0-9 or _ characters at all: falls back to the
       regex over the whole table, since there is nothing to look up.

The build runs in batches of BATCH_DOCS rows (by rowid) so memory stays
bounded. Each batch is one transaction and is recorded in build_progress,
so an interrupted run resumes at the first unfinished batch when run again.
English_Abstracts.duckdb is opened read only and never modified.

Run directly (edit the constants below first, no command line arguments):

    python build_word_index.py

Tip: set MAX_BATCHES_THIS_RUN = 1 for a first run to see batch timing.

Author: Harsh Padsala
Created: 2026-10-07
Updated: 2026-10-07 (defaults set for a first one batch test run, verification off)
Updated: 2026-11-01 (keyword_pattern: \b only on a side that starts or ends
with a letter, digit or _, so keywords like "(ABCD1)" can match)
"""

import os
import re
import shutil
import time

import duckdb
import numpy as np

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
ABSTRACTS_DB_PATH = "/home/hpadsala/Research/Stage2/English_Abstracts.duckdb"
ABSTRACTS_TABLE = "works"  # columns: doc_id, abstract

WORD_INDEX_DB_PATH = "word_index.duckdb"  # created in the current folder

# Abstracts per batch. Lower it if a batch uses too much memory.
BATCH_DOCS = 1_000_000

# Stop after this many NEW batches (None = run to the end). Useful for a
# timing test: set to 1, check the numbers, then set back to None and rerun.
MAX_BATCHES_THIS_RUN = None  # first test run: one batch only. Set to None for the full build.

# Refuse to start with less free disk than this (GB) next to the index file.
MIN_FREE_GB = 80

# Optional DuckDB limits. None leaves DuckDB's defaults (80% of RAM).
MEMORY_LIMIT = None  # e.g. "200GB"
THREADS = None  # e.g. 16
TEMP_DIRECTORY = None  # e.g. "/home/hpadsala/duckdb_tmp" (where DuckDB spills big sorts)

RUN_BUILD = True
RUN_VERIFICATION = True  # first test run: off (a 1 batch index cannot match the full corpus). Set True after the full build.

# Keywords checked at the end: index result must equal the regex result
# exactly. Each one runs the regex over the whole corpus once (20 to 240s each).
VERIFY_KEYWORDS = [
    "covid-19",
    "B-12",
    "demo-aba-123",
    "infection",
    "neighbour",
    "rule",
    "β-cell",  # beta-cell with the Greek letter, tests non English characters
]

TOKEN_SPLIT_REGEX = "[^a-z0-9_]+"  # keep in sync with split_keyword below


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def rss_gb():
    """Memory used by this process in GiB (Linux only, nan elsewhere)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def format_seconds(seconds):
    """Return a short human readable duration like '3m 07s'."""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


# ---------------------------------------------------------------------
# Lookup functions (used by the verification below and by the pipeline)
# ---------------------------------------------------------------------
def split_keyword(keyword):
    """
    Split a keyword into words the same way abstracts are split.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    list[str]
        Lowercase words made of [a-z0-9_]. Empty if the keyword has none.
    """
    return [t for t in re.split(TOKEN_SPLIT_REGEX, keyword.lower()) if t]


def keyword_pattern(keyword):
    """
    Regex matching `keyword` as a whole word, used by the abstract
    search here and by the chunk and context window matching downstream.

    CHANGE (2026-11-01): was \b<keyword>\b everywhere. \b needs a letter,
    digit or _ on one side, so before "(" (normally preceded by a space)
    it never matches and "(ABCD1)" was never found. \b is now added only
    on a side where the keyword starts or ends with a letter, digit or _.
    Unchanged for every keyword that starts and ends with one.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    str
    """
    word_char = re.compile(r"\w", re.ASCII)
    start = r"\b" if word_char.match(keyword[0]) else ""
    end = r"\b" if word_char.match(keyword[-1]) else ""
    return start + re.escape(keyword) + end


def regex_doc_ids(con, keyword, works_table):
    """
    Ground truth, same search as get_matching_abstracts: regex over every abstract.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
    keyword : str
    works_table : str
        Fully qualified abstracts table, e.g. "src.works".

    Returns
    -------
    numpy.ndarray
        doc_ids, sorted.
    """
    pattern = keyword_pattern(keyword)  # CHANGE (2026-11-01): was rf"\b{re.escape(keyword)}\b"
    ids = con.execute(
        f"SELECT doc_id FROM {works_table} WHERE regexp_matches(abstract, ?, 'i')", [pattern]
    ).fetchnumpy()["doc_id"]
    return np.sort(ids)


def index_doc_ids(con, keyword, works_table):
    """
    Index version of regex_doc_ids. Returns the same doc_ids.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Connection where word_index is reachable unqualified.
    keyword : str
    works_table : str
        Fully qualified abstracts table, used only to confirm phrase
        keywords (and for the no-words fallback).

    Returns
    -------
    numpy.ndarray
        doc_ids, sorted.
    """
    tokens = split_keyword(keyword)

    if not tokens:
        # Nothing to look up (keyword has no a-z, 0-9 or _ characters).
        return regex_doc_ids(con, keyword, works_table)

    if len(tokens) == 1 and keyword.lower() == tokens[0]:
        ids = con.execute("SELECT doc_id FROM word_index WHERE word = ?", [tokens[0]]).fetchnumpy()["doc_id"]
        return np.sort(ids)

    unique_tokens = sorted(set(tokens))
    marks = ",".join("?" * len(unique_tokens))
    pattern = keyword_pattern(keyword)  # CHANGE (2026-11-01): was rf"\b{re.escape(keyword)}\b"
    ids = con.execute(
        f"""
        WITH candidates AS (
            SELECT doc_id FROM word_index
            WHERE word IN ({marks})
            GROUP BY doc_id
            HAVING count(*) = {len(unique_tokens)}
        )
        SELECT w.doc_id FROM {works_table} w
        JOIN candidates c USING (doc_id)
        WHERE regexp_matches(w.abstract, ?, 'i')
        """,
        unique_tokens + [pattern],
    ).fetchnumpy()["doc_id"]
    return np.sort(ids)


# ---------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------
def connect():
    """
    Open the index database (read write) and attach the abstracts database
    read only as `src`. Applies the optional memory, thread and temp settings.

    Returns
    -------
    duckdb.DuckDBPyConnection
    """
    con = duckdb.connect(WORD_INDEX_DB_PATH)
    con.execute(f"ATTACH '{ABSTRACTS_DB_PATH}' AS src (READ_ONLY)")
    if MEMORY_LIMIT:
        con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    if THREADS:
        con.execute(f"SET threads={int(THREADS)}")
    if TEMP_DIRECTORY:
        os.makedirs(TEMP_DIRECTORY, exist_ok=True)
        con.execute(f"SET temp_directory='{TEMP_DIRECTORY}'")
    return con


def check_free_disk():
    """Stop early if the disk holding the index file has less than MIN_FREE_GB free."""
    folder = os.path.dirname(os.path.abspath(WORD_INDEX_DB_PATH)) or "."
    free_gb = shutil.disk_usage(folder).free / 1e9
    print(f"Free disk next to the index file: {free_gb:.0f} GB (minimum required: {MIN_FREE_GB} GB)")
    if free_gb < MIN_FREE_GB:
        raise RuntimeError(
            f"Only {free_gb:.0f} GB free in {folder}; need at least {MIN_FREE_GB} GB. "
            "Free space or lower MIN_FREE_GB."
        )


def build_index(con):
    """
    Build word_index in batches of BATCH_DOCS rows (by rowid). Finished
    batches are recorded in build_progress and skipped on a rerun.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        From connect().
    """
    works = f"src.{ABSTRACTS_TABLE}"

    # Table keeps the same doc_id type as the source. LIMIT 0 creates it empty.
    con.execute(
        f"CREATE TABLE IF NOT EXISTS word_index AS "
        f"SELECT CAST(NULL AS VARCHAR) AS word, doc_id FROM {works} LIMIT 0"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS build_progress ("
        "batch_start BIGINT PRIMARY KEY, batch_end BIGINT, rows_added BIGINT, seconds DOUBLE)"
    )

    max_rowid = con.execute(f"SELECT max(rowid) FROM {works}").fetchone()[0]
    if max_rowid is None:
        print("Abstracts table is empty, nothing to build.")
        return
    total_batches = max_rowid // BATCH_DOCS + 1
    done = {r[0] for r in con.execute("SELECT batch_start FROM build_progress").fetchall()}
    todo = [b * BATCH_DOCS for b in range(total_batches) if b * BATCH_DOCS not in done]
    print(f"Batches: {total_batches} total, {len(done)} already finished, {len(todo)} to do "
          f"(BATCH_DOCS={BATCH_DOCS:,}, max rowid={max_rowid:,})")
    if MAX_BATCHES_THIS_RUN is not None:
        todo = todo[:MAX_BATCHES_THIS_RUN]
        print(f"MAX_BATCHES_THIS_RUN={MAX_BATCHES_THIS_RUN}: doing {len(todo)} batch(es) this run")

    run_start = time.time()
    for n, start in enumerate(todo, 1):
        end = start + BATCH_DOCS
        batch_start_time = time.time()
        rows_before = con.execute("SELECT count(*) FROM word_index").fetchone()[0]
        con.execute("BEGIN TRANSACTION")
        try:
            # ORDER BY word so each batch is stored sorted by word, which lets a
            # lookup skip most blocks. DISTINCT removes repeated words inside
            # one abstract.
            con.execute(
                f"""
                INSERT INTO word_index
                SELECT word, doc_id FROM (
                    SELECT DISTINCT unnest(string_split_regex(lower(abstract), '{TOKEN_SPLIT_REGEX}')) AS word, doc_id
                    FROM {works}
                    WHERE rowid >= {start} AND rowid < {end}
                )
                WHERE word <> ''
                ORDER BY word
                """
            )
            rows_added = con.execute("SELECT count(*) FROM word_index").fetchone()[0] - rows_before
            con.execute(
                "INSERT INTO build_progress VALUES (?, ?, ?, ?)",
                [start, end, rows_added, time.time() - batch_start_time],
            )
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise

        seconds = time.time() - batch_start_time
        elapsed = time.time() - run_start
        eta = elapsed / n * (len(todo) - n)
        size_gb = os.path.getsize(WORD_INDEX_DB_PATH) / 1e9
        print(f"  batch {n}/{len(todo)} (rowid {start:,} to {end:,}): {rows_added:,} rows, {format_seconds(seconds)} | "
              f"RSS {rss_gb():.1f} GiB | index file {size_gb:.1f} GB | ETA {format_seconds(eta)}")

    con.execute("CHECKPOINT")
    total_rows = con.execute("SELECT count(*) FROM word_index").fetchone()[0]
    finished = con.execute("SELECT count(*) FROM build_progress").fetchone()[0]
    size_gb = os.path.getsize(WORD_INDEX_DB_PATH) / 1e9
    print(f"\nBuild finished for this run in {format_seconds(time.time() - run_start)}")
    print(f"Batches finished overall: {finished}/{total_batches} | index rows: {total_rows:,} | file size: {size_gb:.1f} GB")
    if finished < total_batches:
        print("Index is PARTIAL. Run again to continue; do not use it for lookups until all batches are finished.")


# ---------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------
def verify(con):
    """
    For each keyword in VERIFY_KEYWORDS, compare the regex result against the
    index result doc by doc and print timings. Both must be identical.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        From connect().

    Returns
    -------
    bool
        True if every keyword matched exactly.
    """
    works = f"src.{ABSTRACTS_TABLE}"
    print(f"\n{'keyword':16s} {'regex_n':>10s} {'index_n':>10s} {'only_regex':>11s} {'only_index':>11s} "
          f"{'regex_s':>8s} {'index_s':>8s}  identical")
    all_ok = True
    for keyword in VERIFY_KEYWORDS:
        t = time.time()
        a = regex_doc_ids(con, keyword, works)
        regex_s = time.time() - t
        t = time.time()
        b = index_doc_ids(con, keyword, works)
        index_s = time.time() - t
        only_a = len(np.setdiff1d(a, b))
        only_b = len(np.setdiff1d(b, a))
        ok = only_a == 0 and only_b == 0
        all_ok = all_ok and ok
        print(f"{keyword:16s} {len(a):>10,d} {len(b):>10,d} {only_a:>11,d} {only_b:>11,d} "
              f"{regex_s:>8.1f} {index_s:>8.2f}  {ok}")
    print("\nAll keywords identical." if all_ok else "\nMISMATCH found. Do not switch the pipeline to the index yet.")
    return all_ok


def main():
    """Build the index (if RUN_BUILD) and then verify it (if RUN_VERIFICATION)."""
    con = connect()
    try:
        if RUN_BUILD:
            check_free_disk()
            try:
                build_index(con)
            except KeyboardInterrupt:
                print("\nInterrupted. Finished batches are saved; run again to resume.")
                return
        if RUN_VERIFICATION:
            verify(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
