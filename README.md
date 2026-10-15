# Stage 2: Grounded Context Trees from OpenAlex Abstracts

Takes a biomedical keyword → a grounded, one-sentence, cited definition built
only from retrieved corpus sentences (no LLM pretrained knowledge) → expands
its technical sub-terms recursively into a **context tree**, each node
independently grounded against the full 34.7M-abstract corpus.

```mermaid
flowchart LR
    A[34.7M abstracts] --> B[English-only filter]
    B --> C[Sentence chunking + embedding]
    C --> D[Flat numpy files\nenglish_chunk_embeddings/]
    B --> E[Word index\nword_index.duckdb]
    E --> F[Keyword lookup]
    D --> F
    F --> G[FAISS GPU k-means]
    G --> H[Cluster representatives]
    H --> I[Sentence-window\ncontext extraction]
    I --> J[Phi-3.5-mini\ngrounded generation]
    J --> K[word_bank/]
    K -->|children keywords| F
    K --> L[context_trees/tree.json]
```

---

## 1. English-only abstracts

Source: `biology_medicine_openalex.duckdb`, table `works`, 34,713,902 rows, read-only.

- **`detect_language_full.py`** — runs langdetect + langid + fastText over every
  abstract (multiprocessing pool, up to 120 workers), keyset-paginated in
  50k-row batches, checkpointed to `language_report_full.csv` so it's
  resumable. Requires **all three to agree "en"** — one detector alone isn't
  trusted at this scale.
- **`load_english_only_abstracts_database.py`** — one-time join of that report
  against `works`, materialized into `English_Abstracts.duckdb` (32,075,142
  English rows, 92.4%). Done once in pure DuckDB SQL because the old approach
  (`filter_to_english` re-merging the CSV on every keyword) cost ~20s/keyword
  for nothing — language never changes once detected. Refuses to overwrite an
  existing file. Everything downstream reads this file, never the source.
- `detect_language.py` / `utils/detect_language.py` — superseded, per-keyword
  version of the same check.

```mermaid
sequenceDiagram
    participant S as source works
    participant C as language_report_full.csv
    participant E as English_Abstracts.duckdb
    S->>C: detect_language_full.py (once)
    S->>E: load_english_only...py: JOIN on 'en' agreement (once)
    Note over E: every later script reads only this file
```

---

## 2. Chunk embeddings

### 2.1 Embedding scripts

- **`embed_abstracts.py`** (superseded) — one embedding per abstract: splits
  long abstracts into raw token windows, averages the window embeddings.
  Loses sentence-level structure.
- **`embed_abstracts_chunked.py`** (used) — one embedding **per chunk**, where
  a chunk is sentence-aware, not a raw token window:
  - Split by sentence (NLTK) first, never mid-sentence.
  - Greedily pack whole sentences under `MAX_TOKENS=256`.
  - 1-sentence overlap between consecutive chunks (`OVERLAP_SENTENCES=1`), so
    a boundary sentence isn't lost from either side.
  - Overlap dropped (not forced) if it would itself overflow the limit.
  - Raw token split only as a fallback for a single sentence that alone
    exceeds 256 tokens.
  - Model: `all-MiniLM-L6-v2`, 384-dim, batched GPU encoding.

```mermaid
flowchart TD
    A[abstract] --> B[sent_tokenize]
    B --> C{sentence > 256 tok?}
    C -->|rare| D[raw token split]
    C -->|no| E[pack into current chunk]
    E --> F{overflow?}
    F -->|no| E
    F -->|yes| G[close chunk, start next\nwith 1 overlap sentence]
    G --> H{overlap+next still overflows?}
    H -->|yes| I[drop overlap]
    H -->|no| E
    D --> J[embed each chunk]
    I --> J
```

Both scripts: keyset-paginated 10k-row batches, one Parquet file per batch,
resumable (skip batches whose output exists), `--build` consolidates Parquet
into DuckDB in small file-batches (one giant `CREATE TABLE AS SELECT` across
thousands of files OOM'd).

### 2.2 Parquet → flat numpy files (`parquet_to_english_numpy_embeddings.py`)

Why: a DuckDB join for one keyword's chunks cost ~130s regardless of match
count (full table scan). Flat, sorted, memory-mapped numpy files turn that
into a `searchsorted` + contiguous slice, reading only the rows asked for.

| File | Shape | Type | Meaning |
|---|---|---|---|
| `embeddings_f32.npy` | (N, 384) | float32 | the matrix, ~91 GB |
| `chunk_doc_ids.npy` | (N,) | int64 | doc_id per row |
| `chunk_ids.npy` | (N,) | int32 | chunk_id per row |
| `doc_index_doc_ids.npy` | (D,) | int64 | sorted distinct doc_ids |
| `doc_index_starts.npy` | (D,) | int64 | first row of each doc |
| `doc_index_counts.npy` | (D,) | int32 | row count of each doc |

N=59,430,659 kept chunks (from 32,075,142 docs); 8,004,209 chunks excluded
(non-English). Rows sorted by `(doc_id, chunk_id)` so one doc's chunks are
contiguous.

```mermaid
flowchart TD
    A[wanted doc_ids] --> B[searchsorted on doc_index_doc_ids]
    B --> C[read matching starts + counts]
    C --> D[build exact row range per doc]
    D --> E[slice embeddings/chunk_doc_ids/chunk_ids\nat those rows only]
```

Decisions:
- Filter is structural only: keep a chunk iff its `doc_id` is in
  `English_Abstracts.duckdb` — no re-detection of language here.
- 64→32-bit cast is **verified exact** per file (cast back, compare, raise if
  any value changed), not assumed safe.
- Disk-space guard before allocating the matrix file.
- Full post-build verification: shape/dtype, sort order, doc-index arithmetic,
  random rows vs. Parquet source, lookup helper exercised on a random sample.
- README for that folder is written **last** — a folder without one means an
  unfinished build.

---

## 3. Word index (`build_word_index.py`)

`word_index.duckdb`: table `word_index(word, doc_id)`. Words = lowercase runs
of `[a-z0-9_]` (same as DuckDB regex `\b`). No stopword/length filtering —
any keyword must stay lookup-able.

```mermaid
flowchart TD
    A[keyword] --> B{split into a-z0-9_ words}
    B -->|0 words| C[regex fallback, whole corpus]
    B -->|1 word| D[single lookup: word_index]
    B -->|2+ words| E[word_index IN, GROUP BY doc_id\nHAVING count=n -> candidates]
    E --> F[regex-confirm exact phrase,\nonly on candidates]
    D --> G[doc_ids]
    C --> G
    F --> G
```

A regex match always contains every one of its words, so filtering to
candidates first and confirming only those is exact, just far cheaper than
regexing all 32M rows.

- Built in 1M-doc batches, each a transaction, resumable via `build_progress`.
- Stored pre-sorted by word per batch (faster lookup, skips storage blocks).
- Verified against ground-truth regex on 7 adversarial keywords (hyphens,
  digits, non-Latin chars, plain words). One known, accepted mismatch: `U+0130`
  (İ) case-folds differently between DuckDB `lower()` and the regex engine.

---

## 4. Clustering (`cluster_keyword.py` + `build_cluster_representatives.py`)

```mermaid
flowchart TD
    A[keyword] --> B[word index lookup]
    B --> C{>1M matches?}
    C -->|yes| D[sample to 1M, fixed seed]
    C -->|no| E[use all]
    D --> F
    E --> F[mmap lookup into\nenglish_chunk_embeddings]
    F --> G[k = min 50, n_matched]
    G --> H[L2-normalize chunks]
    H --> I[faiss.Kmeans GPU,\nspherical=True]
    I --> J[closest chunk to each\ncentroid = representative]
    J --> K[fetch abstract text\nONLY for the winners]
    K --> L[clusters_keyword.csv]
```

Decisions:
- Cosine similarity via L2-normalized vectors + spherical k-means (centroids
  re-normalized each iteration) — Euclidean distance on unit vectors ==
  cosine ranking.
- FAISS GPU k-means replaced an earlier sklearn CPU version (kept commented
  out for reference) once per-keyword chunk counts made CPU too slow.
  `nredo`=10 (k<100) or 3, matching the old `n_init`; `niter=20`.
- Target k=50 representative chunks/keyword, capped down if fewer abstracts matched.
- Two bugs fixed during the FAISS migration:
  - squared distances can be tiny-negative from float rounding → `sqrt` gives
    `nan` → `argmin` can silently pick the wrong chunk. Fixed: clip at 0.
  - `faiss.Kmeans(gpu=True)` allocates fresh GPU resources every call; across
    a long multi-keyword run this fragmented GPU memory and crashed later
    keywords. Fixed: explicit `del` + `gc.collect()` after each clustering
    call, plus clearing PyTorch's cached GPU memory right before each
    `faiss.Kmeans` call (the generation model keeps that cache warm).
- Abstract text is fetched only for the ~50 winning docs, after clustering —
  never for the full (up to 1M) candidate pool.

`build_cluster_representatives.py` additionally:
- Reconstructs each winner's `chunk_text` by re-running the exact same
  sentence-chunking logic as `embed_abstracts_chunked.py` (kept byte-for-byte
  in sync).
- Verifies that reconstruction by re-embedding it and comparing cosine
  similarity against the stored embedding at that row (warns below 0.999 —
  a canary for chunking-logic drift between the two scripts).
- Writes `clusters_<keyword>.csv`: cluster_id, cluster_size_chunks, doc_id,
  chunk_id, distance_to_centroid, abstract, chunk_text,
  embedding_verification_score.

---

## 5. Context windows (`add_context_windows.py`)

- `local_context` — the single sentence containing the keyword.
- `intermediate_context` — that sentence ± 1 neighbor each side (omitted if
  missing, never padded).

```mermaid
flowchart TD
    A[abstract sentences] --> B[sentences containing keyword]
    B --> C{any also inside\nthe winning chunk_text?}
    C -->|yes| D[anchor = first match\ninside chunk_text]
    C -->|no| E[anchor = first occurrence\nin whole abstract]
    D --> F[local_context = anchor]
    E --> F
    F --> G[intermediate_context =\nanchor + prev + next]
```

Why prefer a sentence inside the winning chunk: a chunk wins by *embedding*
distance, not by literally containing the keyword, so anchoring there keeps
evidence tied to the text the embedding was actually computed from.

---

## 6. Grounded definition generation (`generate_grounded_definitions.py`)

Model: `microsoft/Phi-3.5-mini-instruct`. Two context levels used —
`local` (1 sentence) and `intermediate` (≤3 sentences). A `full` (whole
abstract) level was tried and dropped: exceeds GPU memory across 50
representatives regardless of model.

**Schema (`GroundedDefinition`, pydantic):** `keyword`, `definition` (exactly
one sentence, keyword as subject near the start), `technical_keywords` (2-5
single words drawn from the definition sentence — these become tree
children), `supporting_claims` (≤15 real doc_ids). `technical_keywords` is
placed before `supporting_claims` in the schema — a variable-length list
right before another field was observed to hurt output fidelity on this model.

### Retry loop — 3 checks, each with its own retry budget (`MAX_RETRIES_PER_CHECK=2`)

```mermaid
flowchart TD
    A[generate] --> B{parses as JSON?}
    B -->|no| C[retry: ask for short,\ncomplete JSON]
    B -->|yes| D{keyword near start\nof definition?}
    D -->|no| E[retry: quote back failed\ndefinition, demand subject]
    D -->|yes| F{>=2 technical_keywords\nafter cleanup?}
    F -->|no| G[retry: quote back list,\nrestate rules]
    F -->|yes| H[done]
    C --> A
    E --> A
    G --> A
```

First failing check wins and retries; once its budget is exhausted the loop
stops entirely (doesn't move to later checks). Retries use higher temperature
(0.3 vs 0.05) — low-temp regeneration tends to reproduce the same miss.

**Technical-keyword cleanup**: multi-word phrase → last word (not dropped);
drop duplicates/single chars/the keyword itself; drop a fixed generic-word
stoplist (`part`, `system`, `process`, `factor`, `type`, etc.); cap at 5. The
*cleaned* count is what the retry check measures.

---

## 7. Context tree pipeline (`build_context_tree.py`)

BFS: each node's `technical_keywords` become its children.

```mermaid
flowchart TD
    A[root, depth 1] --> B[get_or_build_word_bank_entry]
    B --> C{already in word_bank?}
    C -->|yes| D[reuse]
    C -->|no| E[cluster -> context windows\n-> generate -> write word_bank]
    D --> F[entry.children]
    E --> F
    F --> G{depth < DEPTH_CAP=4?}
    G -->|yes| H[enqueue each child]
    G -->|no| I[leaf, not expanded]
    H --> J{child already visited\nin THIS tree?}
    J -->|yes| K[shown as node,\nduplicate: true, not expanded]
    J -->|no| B
```

Decisions:
- Every keyword grounds against the **full corpus**, never just the parent's
  evidence — children aren't biased toward whatever documents mentioned the parent.
- **Word bank is global** (persists across all trees, keyed by keyword);
  **visited set is per-tree** — a recurring keyword is still shown as a node
  each place it appears, but only expanded the first time.
- `DEPTH_CAP=4`, `MAX_CHILDREN=5` (matches the 2-5 technical_keywords cap).
- Definitions are filled in only after the whole BFS finishes
  (`fill_definitions`), so nothing partial gets written mid-build.
- Generation model loaded once for the whole run, unloaded in a `finally`
  block even on crash.
- A keyword with no matches/no English abstracts is marked
  `"status": "failed"`, `"definition": null` — reported, not fatal.

**Word bank layout**, one folder per keyword:
```
word_bank/<keyword>/
├── clusters_<keyword>.csv     # full cluster + context data
├── generation_<keyword>.json  # raw + parsed model output
└── definition.json            # {keyword, definition, context_level_used, keyword_verified, children}
```

Real example, `word_bank/endometriosis/definition.json`:
```json
{
  "keyword": "endometriosis",
  "definition": "Endometriosis is a common inflammatory estrogen-dependent gynecological disorder, associated with pelvic pain and reduced fertility in women.",
  "children": ["inflammatory", "estrogen-dependent", "gynecological", "pain", "fertility"]
}
```

`context_trees/<root>/tree.json` nodes reference keyword + definition +
children; a `duplicate: true` node has empty children but still carries its
own definition from the shared word bank entry.

---

## 8. Evaluation (`evaluation_suite.py`)

LLM judge (`Qwen2.5-7B`), 3 reference-free checks:

1. **Retrieval relevancy (1-5)** — is one representative, alone, relevant
   evidence for the keyword? Scored per context level.
2. **Cited groundedness (1-5)** — does the definition hold up against only the
   doc_ids it cites? First checks the cited doc_ids actually exist.
3. **Entire-context groundedness (1-5)** — same question, judge sees *all*
   representatives at that level, not just cited ones.

Outputs: `RAG_Eval/relevancy_<kw>.json`, `groundedness_whole_<kw>.json`,
`groundedness_entire_context_<kw>.json`.

---

## 9. Entry points

- **`run_full_pipeline.py`** — single-keyword driver: cluster → context
  windows → generate → evaluate. Loads each heavy model once across all
  keywords; skips clustering if `clusters_<keyword>.csv` already exists;
  failures at one stage skip later stages for that keyword, not the run.
- **`build_context_tree.py`** — the tree driver (§7).
- **`context-tree-viewer/`** — React/Vite app to browse a built `tree.json`.

```mermaid
flowchart TD
    subgraph S1["one-time"]
        dlf[detect_language_full.py] --> loe[load_english_only...py]
        eac[embed_abstracts_chunked.py] --> p2n[parquet_to_english_numpy...py]
        bwi[build_word_index.py]
    end
    loe --> p2n
    loe --> bwi

    subgraph S2["per keyword"]
        ck[cluster_keyword.py] --> bcr[build_cluster_representatives.py]
        bcr --> acw[add_context_windows.py]
        acw --> ggd[generate_grounded_definitions.py]
    end
    bwi --> ck
    p2n --> ck

    ggd --> bct[build_context_tree.py]
    bct -->|children feed back| bcr
    bct --> wb[word_bank/]
    bct --> ct[context_trees/]

    bcr --> rfp[run_full_pipeline.py]
    ggd --> rfp
    rfp --> es[evaluation_suite.py]
```

---

## 10. Disk layout

| Path | What |
|---|---|
| `English_Abstracts.duckdb` | English-only `works` table |
| `language_report_full.csv` | per-doc language labels |
| `chunk_embeddings_output/` | per-batch chunk embedding Parquet files |
| `chunk_embeddings.duckdb` | consolidated chunk embeddings |
| `english_chunk_embeddings/` | flat float32 numpy files, English-only |
| `word_index.duckdb` | `word_index(word, doc_id)` |
| `cluster_representatives/` | per-keyword cluster CSVs (standalone runs) |
| `evaluation_results/` | generation results, both context levels |
| `RAG_Eval/` | judge-scored evaluation outputs |
| `word_bank/<keyword>/` | persistent, cross-tree grounded entry |
| `context_trees/<root>/tree.json` | one built tree |
| `context-tree-viewer/` | tree viewer app |

## Glossary

- **doc_id** — stable integer key of one abstract; everything traces back to it.
- **chunk** — sentence-grouped, token-limited piece of an abstract; the embedding/clustering unit.
- **cluster representative** — chunk closest to its cluster centroid.
- **context level** — `local` (1 sentence) or `intermediate` (≤3 sentences) evidence.
- **word bank** — persistent, keyword-keyed store of every grounded definition.
- **context tree** — one root's BFS expansion into its own technical sub-terms.
