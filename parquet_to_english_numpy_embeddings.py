"""
parquet_to_english_numpy_embeddings.py

PURPOSE
    Convert the chunk embeddings of the English abstracts from parquet files into
    flat numpy files, so the chunks of a keyword's documents can be read in a
    fraction of the time the DuckDB join needs.

WHY
    The DuckDB join over `chunk_embeddings` takes about 130 seconds per keyword,
    whatever the number of matches, because it scans the whole table. The files
    built here keep the rows of one document next to each other and are opened
    with memory mapping, so only the rows that are asked for are read from disk.

INPUTS
    PARQUET_DIR          Parquet files with the columns doc_id (int64),
                         chunk_id (int64) and embedding (list of floats).
    ABSTRACTS_DB_PATH    DuckDB file whose table ABSTRACTS_TABLE lists the English
                         documents. A chunk is kept only if its doc_id is in that
                         table. No language detection is done here.

OUTPUT (inside OUTPUT_DIR)
    embeddings_f32.npy       Matrix of shape (rows, vector length), float32.
    chunk_doc_ids.npy        doc_id of every matrix row.
    chunk_ids.npy            chunk_id of every matrix row.
    doc_index_doc_ids.npy    Sorted doc_ids that have chunks.
    doc_index_starts.npy     First matrix row of each of those documents.
    doc_index_counts.npy     Number of chunks of each of those documents.
    README.md                Description of the layout with the numbers of this build.
                             It is written last, so a folder without it is unfinished.
    Rows are sorted by (doc_id, chunk_id), so all chunks of a document are adjacent.

STEPS
    1. Read doc_id and chunk_id of every parquet file and keep the English rows.
    2. Sort the kept rows by (doc_id, chunk_id) and write the five small files.
    3. Check the free disk space, then write the float32 matrix file by file.
       The script stops with an error if the float32 conversion would change
       any value.
    4. Verify the result (random rows against the parquet source, document index
       checks, lookup helper) and write the README.

USAGE (run from the Stage2 folder)
    python parquet_to_english_numpy_embeddings.py

    The script always builds from the start. Delete OUTPUT_DIR first if an earlier
    attempt left files behind.

READING THE RESULT
    from parquet_to_english_numpy_embeddings import load_chunks_for_docs
    doc_ids, chunk_ids, embeddings = load_chunks_for_docs(my_doc_ids, "english_chunk_embeddings")

Author: Harsh Padsala
Created: 2026-10-07
Updated: 2026-10-07
"""

import glob
import os
import shutil
import time
from datetime import date

import duckdb
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PARQUET_DIR = "chunk_embeddings_output"
ABSTRACTS_DB_PATH = "/home/hpadsala/Research/Stage2/English_Abstracts.duckdb"
ABSTRACTS_TABLE = "works"
OUTPUT_DIR = "english_chunk_embeddings"

LOG_EVERY_FILES = 50       # Print progress after this many parquet files.
FREE_DISK_MARGIN_GB = 20   # Free space required on top of the matrix size.
VERIFY_SAMPLE_ROWS = 3000  # Random output rows compared with the parquet source.
VERIFY_SAMPLE_DOCS = 500   # Random documents used to test the lookup helper.
VERIFY_SEED = 42           # Seed of the verification sample.

# File names inside OUTPUT_DIR
MATRIX_FILE = "embeddings_f32.npy"
CHUNK_DOC_IDS_FILE = "chunk_doc_ids.npy"
CHUNK_IDS_FILE = "chunk_ids.npy"
DOC_INDEX_DOC_IDS_FILE = "doc_index_doc_ids.npy"
DOC_INDEX_STARTS_FILE = "doc_index_starts.npy"
DOC_INDEX_COUNTS_FILE = "doc_index_counts.npy"
SMALL_FILES = (
    CHUNK_DOC_IDS_FILE,
    CHUNK_IDS_FILE,
    DOC_INDEX_DOC_IDS_FILE,
    DOC_INDEX_STARTS_FILE,
    DOC_INDEX_COUNTS_FILE,
)
README_FILE = "README.md"

_START_TIME = time.time()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _log(message):
    """Print a message with the seconds elapsed since the script started."""
    print(f"[{time.time() - _START_TIME:8.1f}s] {message}", flush=True)


def _out(name):
    """Return the path of a file inside OUTPUT_DIR."""
    return os.path.join(OUTPUT_DIR, name)


def _block_starts(sizes):
    """Return the index of the first element of each block, given the block sizes."""
    return np.concatenate([[0], np.cumsum(sizes)])[:-1]


def list_parquet_files():
    """Return the parquet files of PARQUET_DIR in name order."""
    files = sorted(glob.glob(os.path.join(PARQUET_DIR, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {PARQUET_DIR!r}. Run from the Stage2 folder.")
    return files


def load_english_doc_ids():
    """Return the sorted doc_ids of the English abstracts table."""
    con = duckdb.connect(ABSTRACTS_DB_PATH, read_only=True)
    try:
        ids = con.execute(f"SELECT doc_id FROM {ABSTRACTS_TABLE}").fetchnumpy()["doc_id"]
    finally:
        con.close()
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    if ids.size == 0:
        raise ValueError(f"{ABSTRACTS_TABLE} in {ABSTRACTS_DB_PATH} has no rows.")
    return ids


def is_member(sorted_ids, values):
    """Return a boolean array telling whether each value is present in the sorted array `sorted_ids`."""
    positions = np.searchsorted(sorted_ids, values)
    positions[positions == sorted_ids.size] = 0
    return sorted_ids[positions] == values


def read_vector_dim(path):
    """Return the length of the embedding vectors, read from the first row of one parquet file."""
    column = pq.read_table(path, columns=["embedding"])["embedding"].combine_chunks()
    return int(pc.list_value_length(column)[0].as_py())


def embeddings_to_matrix(table, dim):
    """
    Convert the `embedding` list column of a parquet table to a 2D numpy array.

    Parameters
    ----------
    table : pyarrow.Table
        Table with an `embedding` column of lists.
    dim : int
        Expected vector length.

    Returns
    -------
    numpy.ndarray
        Array of shape (rows, dim). Raises ValueError for null embeddings or
        vectors whose length is not `dim`.
    """
    column = table["embedding"].combine_chunks()
    if column.null_count > 0:
        raise ValueError("Found null embeddings in a parquet file.")
    lengths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
    if not np.all(lengths == dim):
        raise ValueError(f"Found embeddings whose length is not {dim}.")
    flat = column.flatten().to_numpy(zero_copy_only=False)
    return flat.reshape(len(table), dim)


# ---------------------------------------------------------------------------
# Steps 1 and 2: choose the rows and write the small files
# ---------------------------------------------------------------------------
def read_row_ids(files):
    """
    Read doc_id and chunk_id of every parquet file.

    Returns
    -------
    tuple
        (doc_ids, chunk_ids, rows_per_file), the first two concatenated in file order.
    """
    doc_parts, chunk_parts, rows_per_file = [], [], []
    for i, path in enumerate(files):
        table = pq.read_table(path, columns=["doc_id", "chunk_id"])
        if table["doc_id"].null_count or table["chunk_id"].null_count:
            raise ValueError(f"Null doc_id or chunk_id in {path}")
        doc_parts.append(table["doc_id"].to_numpy().astype(np.int64, copy=False))
        chunk_parts.append(table["chunk_id"].to_numpy().astype(np.int64, copy=False))
        rows_per_file.append(len(table))
        if (i + 1) % 500 == 0:
            _log(f"  read {i + 1:,} files")
    return np.concatenate(doc_parts), np.concatenate(chunk_parts), np.array(rows_per_file, dtype=np.int64)


def sort_rows(doc_kept, chunk_kept):
    """
    Sort the kept rows by (doc_id, chunk_id).

    Returns
    -------
    tuple
        (dest, doc_sorted, chunk_sorted). dest[j] is the final position of kept
        row j, so the rows of a parquet file can be written straight to their
        place in the matrix.
    """
    already_sorted = bool(
        np.all(
            (doc_kept[1:] > doc_kept[:-1])
            | ((doc_kept[1:] == doc_kept[:-1]) & (chunk_kept[1:] >= chunk_kept[:-1]))
        )
    )
    if already_sorted:
        return np.arange(doc_kept.size, dtype=np.int64), doc_kept, chunk_kept

    _log("  parquet rows are not in (doc_id, chunk_id) order: sorting")
    order = np.lexsort((chunk_kept, doc_kept))
    dest = np.empty(doc_kept.size, dtype=np.int64)
    dest[order] = np.arange(doc_kept.size, dtype=np.int64)
    return dest, doc_kept[order], chunk_kept[order]


def build_doc_index(doc_sorted):
    """
    Build the document index of an array of doc_ids sorted in ascending order.

    Returns
    -------
    tuple
        (doc_ids, starts, counts): the distinct doc_ids, the first row of each
        document and its number of rows.
    """
    boundaries = np.flatnonzero(doc_sorted[1:] != doc_sorted[:-1]) + 1
    starts = np.concatenate([[0], boundaries]).astype(np.int64)
    counts = np.diff(np.append(starts, doc_sorted.size)).astype(np.int32)
    return doc_sorted[starts], starts, counts


# ---------------------------------------------------------------------------
# Step 3: write the matrix
# ---------------------------------------------------------------------------
def open_matrix(n_rows, dim):
    """
    Create the output matrix file, after checking that the disk has room for it.

    An older matrix file in OUTPUT_DIR is removed first, so its space counts as free.
    """
    path = _out(MATRIX_FILE)
    if os.path.exists(path):
        os.remove(path)

    need_gb = n_rows * dim * 4 / 1e9 + FREE_DISK_MARGIN_GB
    free_gb = shutil.disk_usage(OUTPUT_DIR).free / 1e9
    _log(f"Matrix needs {need_gb:,.1f} GB including the margin, {free_gb:,.1f} GB free")
    if free_gb < need_gb:
        raise RuntimeError(f"Not enough free disk space: {free_gb:,.1f} GB free, {need_gb:,.1f} GB needed.")
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_rows, dim))


def write_matrix(files, keep, dest, rows_per_file, dim):
    """
    Write the float32 matrix, one parquet file at a time.

    Parameters
    ----------
    files : list of str
        Parquet files in the order used to build `keep`.
    keep : numpy.ndarray
        Boolean array over all source rows: True for the rows to keep.
    dest : numpy.ndarray
        Final matrix row of each kept row, in source order.
    rows_per_file : numpy.ndarray
        Number of rows of each parquet file.
    dim : int
        Vector length.

    Raises
    ------
    RuntimeError
        If converting a vector to float32 would change any value.
    """
    file_start = _block_starts(rows_per_file)
    kept_per_file = np.array([int(keep[s:s + n].sum()) for s, n in zip(file_start, rows_per_file)], dtype=np.int64)
    kept_start = _block_starts(kept_per_file)

    matrix = open_matrix(dest.size, dim)
    t_start = time.time()
    _log(f"Writing {dest.size:,} rows from {len(files):,} parquet files")

    for fi, path in enumerate(files):
        n_rows = int(kept_per_file[fi])
        if n_rows > 0:
            table = pq.read_table(path, columns=["embedding"])
            mask = keep[file_start[fi]:file_start[fi] + rows_per_file[fi]]
            original = embeddings_to_matrix(table, dim)[mask]
            vectors = original.astype(np.float32)
            if not np.array_equal(vectors.astype(original.dtype), original):
                worst = float(np.max(np.abs(vectors.astype(original.dtype) - original)))
                raise RuntimeError(f"Converting {path} to float32 changed values (largest change {worst:.3g}).")

            rows = dest[kept_start[fi]:kept_start[fi] + n_rows]
            if rows[-1] - rows[0] + 1 == n_rows and np.all(np.diff(rows) == 1):
                matrix[rows[0]:rows[0] + n_rows] = vectors  # contiguous block: fast path
            else:
                matrix[rows] = vectors

        done = fi + 1
        if done % LOG_EVERY_FILES == 0 or done == len(files):
            rate = done / max(time.time() - t_start, 1e-9)
            _log(f"  {done:,}/{len(files):,} files | about {(len(files) - done) / rate / 60:,.1f} min left")

    matrix.flush()


# ---------------------------------------------------------------------------
# Reading helper (used by the verification and described in the README)
# ---------------------------------------------------------------------------
def load_chunks_for_docs(doc_ids, folder=None):
    """
    Read all chunks of the given documents.

    Parameters
    ----------
    doc_ids : array like of int
        The documents wanted. Ids that are not in the folder are ignored.
    folder : str or None
        The english_chunk_embeddings folder. None means OUTPUT_DIR.

    Returns
    -------
    tuple
        (chunk_doc_ids, chunk_ids, embeddings) for the chunks found, ordered by
        doc_id then chunk_id. embeddings is a float32 array of shape (n, dim).
    """
    if folder is None:
        folder = OUTPUT_DIR
    index_ids = np.load(os.path.join(folder, DOC_INDEX_DOC_IDS_FILE), mmap_mode="r")
    starts = np.load(os.path.join(folder, DOC_INDEX_STARTS_FILE), mmap_mode="r")
    counts = np.load(os.path.join(folder, DOC_INDEX_COUNTS_FILE), mmap_mode="r")
    matrix = np.load(os.path.join(folder, MATRIX_FILE), mmap_mode="r")
    chunk_doc_ids = np.load(os.path.join(folder, CHUNK_DOC_IDS_FILE), mmap_mode="r")
    chunk_ids = np.load(os.path.join(folder, CHUNK_IDS_FILE), mmap_mode="r")

    wanted = np.unique(np.asarray(doc_ids, dtype=np.int64))
    positions = np.searchsorted(index_ids, wanted)
    positions_safe = np.minimum(positions, len(index_ids) - 1)
    positions = positions[np.asarray(index_ids[positions_safe]) == wanted]
    if positions.size == 0:
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty((0, matrix.shape[1]), dtype=np.float32))

    doc_starts = np.asarray(starts[positions], dtype=np.int64)
    doc_counts = np.asarray(counts[positions], dtype=np.int64)
    offsets = np.cumsum(doc_counts) - doc_counts
    rows = np.repeat(doc_starts - offsets, doc_counts) + np.arange(int(doc_counts.sum()), dtype=np.int64)
    return np.asarray(chunk_doc_ids[rows]), np.asarray(chunk_ids[rows]), np.asarray(matrix[rows])


# ---------------------------------------------------------------------------
# Step 4: verification and README
# ---------------------------------------------------------------------------
def count_sample_mismatches(files, keep, dest, rows_per_file, dim, rows):
    """
    Compare sampled output rows with the parquet files they came from.

    Parameters
    ----------
    files, keep, dest, rows_per_file, dim
        The same values that were used to write the matrix.
    rows : numpy.ndarray
        Output row numbers to check.

    Returns
    -------
    tuple
        (parquet files with a mismatch, parquet files checked).
    """
    file_start = _block_starts(rows_per_file)
    matrix = np.load(_out(MATRIX_FILE), mmap_mode="r")
    chunk_doc_ids = np.load(_out(CHUNK_DOC_IDS_FILE), mmap_mode="r")
    chunk_ids = np.load(_out(CHUNK_IDS_FILE), mmap_mode="r")

    # Output row -> position among kept rows -> position among all source rows.
    kept_position = np.empty(dest.size, dtype=np.int64)
    kept_position[dest] = np.arange(dest.size, dtype=np.int64)
    source_row = np.flatnonzero(keep)[kept_position[rows]]
    file_of = np.searchsorted(file_start, source_row, side="right") - 1
    row_in_file = source_row - file_start[file_of]

    bad_files = 0
    for fi in np.unique(file_of):
        selected = np.flatnonzero(file_of == fi)
        table = pq.read_table(files[fi])
        r, out_rows = row_in_file[selected], rows[selected]
        same_ids = (
            np.array_equal(table["doc_id"].to_numpy()[r], np.asarray(chunk_doc_ids[out_rows]))
            and np.array_equal(table["chunk_id"].to_numpy()[r], np.asarray(chunk_ids[out_rows]))
        )
        source_vectors = embeddings_to_matrix(table, dim)[r].astype(np.float32)
        same_vectors = np.array_equal(source_vectors, np.asarray(matrix[out_rows]))
        if not (same_ids and same_vectors):
            bad_files += 1
    return bad_files, int(np.unique(file_of).size)


def verify(files, keep, dest, rows_per_file, dim, english_ids):
    """
    Check the finished files and print one line per check.

    Checks: file shapes, sorted order, document index arithmetic, English only,
    random rows against the parquet source, and the lookup helper.

    Returns
    -------
    bool
        True if every check passed.
    """
    results = []

    def record(name, passed, detail=""):
        results.append(bool(passed))
        print(f"  [{'PASS' if passed else 'FAIL'}] {name} {detail}")

    _log("Verification")
    n_rows = dest.size
    matrix = np.load(_out(MATRIX_FILE), mmap_mode="r")
    chunk_doc_ids = np.load(_out(CHUNK_DOC_IDS_FILE), mmap_mode="r")
    chunk_ids = np.load(_out(CHUNK_IDS_FILE), mmap_mode="r")
    index_ids = np.load(_out(DOC_INDEX_DOC_IDS_FILE))
    starts = np.load(_out(DOC_INDEX_STARTS_FILE))
    counts = np.load(_out(DOC_INDEX_COUNTS_FILE))

    record("matrix shape and type", matrix.shape == (n_rows, dim) and matrix.dtype == np.float32, f"{matrix.shape}")
    record("per row files have one entry per row", len(chunk_doc_ids) == n_rows and len(chunk_ids) == n_rows)
    record("document index adds up",
           int(counts.sum()) == n_rows and int(starts[0]) == 0
           and np.array_equal(starts[1:], np.cumsum(counts, dtype=np.int64)[:-1]))
    record("document index doc_ids strictly increasing", np.all(index_ids[1:] > index_ids[:-1]))
    record("chunk_doc_ids sorted", np.all(np.asarray(chunk_doc_ids[1:]) >= np.asarray(chunk_doc_ids[:-1])))
    record("document index matches chunk_doc_ids", np.array_equal(np.asarray(chunk_doc_ids[starts]), index_ids))
    record("every document is in the English table", is_member(english_ids, index_ids).all())

    rng = np.random.default_rng(VERIFY_SEED)
    rows = np.sort(rng.choice(n_rows, size=min(VERIFY_SAMPLE_ROWS, n_rows), replace=False))
    bad_files, files_checked = count_sample_mismatches(files, keep, dest, rows_per_file, dim, rows)
    record("random rows equal the parquet source", bad_files == 0,
           f"({rows.size:,} rows from {files_checked:,} files)")

    sample_docs = rng.choice(index_ids, size=min(VERIFY_SAMPLE_DOCS, index_ids.size), replace=False)
    got_docs, _, _ = load_chunks_for_docs(sample_docs)
    record("lookup helper returns the right number of rows",
           got_docs.size == int(counts[np.searchsorted(index_ids, sample_docs)].sum()))
    record("lookup helper returns only the asked documents", is_member(np.sort(sample_docs), got_docs).all())
    record("lookup helper ignores unknown doc_ids", load_chunks_for_docs(np.array([-1, -2]))[0].size == 0)

    ok = all(results)
    print("  RESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


README_TEMPLATE = """# english_chunk_embeddings

Chunk embeddings of the English abstracts only, stored as flat numpy files.
Reading the chunks of a keyword's documents from these files is much faster than
joining against the DuckDB table, because the rows of one document sit next to
each other and the files can be opened without loading them into memory.

Built on @@DATE@@ with parquet_to_english_numpy_embeddings.py (author Harsh Padsala).

## Where the data came from

- Source: the parquet files in `@@PARQUET_DIR@@` (@@N_FILES@@ files, @@N_SOURCE_ROWS@@ chunk rows).
  Those files hold doc_id, chunk_id and the embedding stored as 64 bit numbers.
- Filter: only documents whose doc_id is in the `@@TABLE@@` table of `English_Abstracts.duckdb`
  are kept. No language detection is done in this build. The rule is "is the document in
  the English abstracts table".
- Kept: @@N_KEPT_ROWS@@ chunks from @@N_KEPT_DOCS@@ documents.
  Excluded: @@N_EXCLUDED_ROWS@@ chunks whose documents are not in the English table.
- Vectors are converted from 64 bit to 32 bit numbers. The build stops if this conversion
  would change any value, so the stored vectors equal the originals exactly.

## Files

Let N = @@N_KEPT_ROWS@@ (number of chunks) and D = @@N_KEPT_DOCS@@ (number of documents).
The vector length is @@DIM@@.

| File | Shape | Type | Meaning |
|---|---|---|---|
| `embeddings_f32.npy` | (N, @@DIM@@) | float32 | One embedding per row. About @@MATRIX_GB@@ GB. |
| `chunk_doc_ids.npy` | (N,) | int64 | doc_id of each matrix row. |
| `chunk_ids.npy` | (N,) | @@CHUNK_DTYPE@@ | chunk_id of each matrix row. |
| `doc_index_doc_ids.npy` | (D,) | int64 | Sorted list of all doc_ids that have chunks. |
| `doc_index_starts.npy` | (D,) | int64 | For each document, the first matrix row of its chunks. |
| `doc_index_counts.npy` | (D,) | int32 | For each document, how many chunks it has. |

The five small files add up to about @@SMALL_FILES_GB@@ GB. The matrix is the large one.

## Row order

Rows are sorted by doc_id, then chunk_id. All chunks of one document are therefore next to
each other. If `doc_index_doc_ids[i]` is a document, its chunks are the matrix rows
`doc_index_starts[i]` up to `doc_index_starts[i] + doc_index_counts[i] - 1`.

## How to read the chunks of some documents

With the helper in the build script:

```python
from parquet_to_english_numpy_embeddings import load_chunks_for_docs

doc_ids, chunk_ids, embeddings = load_chunks_for_docs(my_doc_ids, folder="english_chunk_embeddings")
```

The same thing with plain numpy:

```python
import numpy as np

folder = "english_chunk_embeddings"
index_ids = np.load(f"{folder}/doc_index_doc_ids.npy", mmap_mode="r")
starts = np.load(f"{folder}/doc_index_starts.npy", mmap_mode="r")
counts = np.load(f"{folder}/doc_index_counts.npy", mmap_mode="r")
matrix = np.load(f"{folder}/embeddings_f32.npy", mmap_mode="r")

wanted = np.unique(np.asarray(my_doc_ids, dtype=np.int64))
pos = np.searchsorted(index_ids, wanted)
pos = np.minimum(pos, len(index_ids) - 1)
pos = pos[np.asarray(index_ids[pos]) == wanted]       # keep only doc_ids that exist here
first_rows = np.asarray(starts[pos], dtype=np.int64)
n_rows = np.asarray(counts[pos], dtype=np.int64)
rows = np.concatenate([np.arange(a, a + n) for a, n in zip(first_rows, n_rows)])
embeddings = matrix[rows]                              # float32, shape (len(rows), @@DIM@@)
```

The helper does the same and builds the row list for many documents at once, so prefer it.

`mmap_mode="r"` opens a file without reading it. Only the rows you index are read from disk.

## Things to know

- Only vectors are stored, not chunk text. The text of a chunk is rebuilt from the abstract
  with the tokenizer when it is needed (this is what the pipeline already does).
- The files describe the abstracts that existed when they were built. New abstracts need to
  be chunked and embedded, and the files need to be rebuilt or extended.
- Documents outside the English table are not here. A keyword search that goes through the
  word index cannot return them anyway.
- This README is written last. A folder without it comes from an unfinished build.
"""


def write_readme(n_files, n_source_rows, n_kept_rows, n_kept_docs, dim, chunk_dtype):
    """Write README.md with the real numbers of this build."""
    matrix_gb = n_kept_rows * dim * 4 / 1e9
    small_files_gb = sum(os.path.getsize(_out(name)) for name in SMALL_FILES) / 1e9
    replacements = {
        "@@DATE@@": date.today().isoformat(),
        "@@PARQUET_DIR@@": PARQUET_DIR,
        "@@N_FILES@@": f"{n_files:,}",
        "@@N_SOURCE_ROWS@@": f"{n_source_rows:,}",
        "@@TABLE@@": ABSTRACTS_TABLE,
        "@@N_KEPT_ROWS@@": f"{n_kept_rows:,}",
        "@@N_KEPT_DOCS@@": f"{n_kept_docs:,}",
        "@@N_EXCLUDED_ROWS@@": f"{n_source_rows - n_kept_rows:,}",
        "@@DIM@@": str(dim),
        "@@MATRIX_GB@@": f"{matrix_gb:,.0f}",
        "@@SMALL_FILES_GB@@": f"{small_files_gb:,.1f}",
        "@@CHUNK_DTYPE@@": np.dtype(chunk_dtype).name,
    }
    text = README_TEMPLATE
    for token, value in replacements.items():
        text = text.replace(token, value)
    with open(_out(README_FILE), "w") as handle:
        handle.write(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Build the english_chunk_embeddings folder from the parquet files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    readme_path = _out(README_FILE)
    if os.path.exists(readme_path):
        os.remove(readme_path)  # an unfinished rebuild must not look finished

    files = list_parquet_files()
    _log(f"{len(files):,} parquet files in {PARQUET_DIR!r}")

    # Step 1: choose the rows
    english_ids = load_english_doc_ids()
    dim = read_vector_dim(files[0])
    _log(f"English documents: {english_ids.size:,} | vector length: {dim}")

    doc_all, chunk_all, rows_per_file = read_row_ids(files)
    keep = is_member(english_ids, doc_all)
    doc_kept, chunk_kept = doc_all[keep], chunk_all[keep]
    n_source_rows, n_kept_rows = int(doc_all.size), int(doc_kept.size)
    del doc_all, chunk_all
    if n_kept_rows == 0:
        raise ValueError("No chunk rows belong to the English documents. Check the doc_id types.")
    _log(f"Source rows: {n_source_rows:,} | kept (English) rows: {n_kept_rows:,} | "
         f"excluded rows: {n_source_rows - n_kept_rows:,}")

    # Step 2: sort and write the small files
    dest, doc_sorted, chunk_sorted = sort_rows(doc_kept, chunk_kept)
    del doc_kept, chunk_kept
    doc_index_ids, starts, counts = build_doc_index(doc_sorted)
    chunk_dtype = np.int32 if int(chunk_sorted.max()) < 2**31 else np.int64

    np.save(_out(CHUNK_DOC_IDS_FILE), doc_sorted)
    np.save(_out(CHUNK_IDS_FILE), chunk_sorted.astype(chunk_dtype))
    np.save(_out(DOC_INDEX_DOC_IDS_FILE), doc_index_ids)
    np.save(_out(DOC_INDEX_STARTS_FILE), starts)
    np.save(_out(DOC_INDEX_COUNTS_FILE), counts)
    _log(f"Wrote the five small files ({doc_index_ids.size:,} documents)")

    # Step 3: write the matrix
    write_matrix(files, keep, dest, rows_per_file, dim)

    # Step 4: verify and document
    if not verify(files, keep, dest, rows_per_file, dim, english_ids):
        _log("Verification failed. No README was written, so the folder is marked as unfinished.")
        return
    write_readme(len(files), n_source_rows, n_kept_rows, int(doc_index_ids.size), dim, chunk_dtype)
    _log(f"Done. Files are in {OUTPUT_DIR!r}")


if __name__ == "__main__":
    main()