"""
Sentence-window context extraction for cluster representatives.

Adds two columns to an existing cluster_representatives/clusters_<keyword>.csv:
    intermediate_context - up to 3 sentences (previous, current, next)
                            centered on the keyword's sentence. Missing
                            neighbors (keyword sentence is first/last in
                            the abstract) are simply omitted, never padded.
    local_context        - the single sentence containing the keyword.

Sentence selection logic:
    1. Locate every sentence in the abstract containing the keyword as
       an exact whole word (case-insensitive).
    2. Prefer whichever of those sentences also appears inside the
       representative's own chunk_text (the chunk that actually won
       the cluster), since that's the text the embedding was based on.
    3. If more than one qualifying sentence remains, take the first.
    4. If none of the keyword sentences fall inside chunk_text (can
       happen since the winning chunk is chosen by embedding distance,
       not by containing the keyword itself), fall back to the first
       keyword occurrence in the full abstract.

Input:  KEYWORDS (list of str, set below)
Output: overwrites cluster_representatives/clusters_<keyword>.csv in
        place with intermediate_context and local_context columns added.

Run directly:

    python add_context_windows.py

Author: Harsh Padsala
Updated: 2026-10-15 (log output reduced to timestamped one line messages with
the seconds of each step; banners and "Saved" or "Updated" lines removed)
Updated: 2026-11-01 (search_forms: context windows are built around any of
the forms the keyword was searched as, e.g. "protamine sulfate", or "(ABCD1)"
and "ABCD1"; matching uses build_word_index.keyword_pattern; the file name
keeps the keyword)
"""

import os
import re
import time

import pandas as pd
from nltk.tokenize import sent_tokenize

from build_word_index import keyword_pattern  # CHANGE (2026-11-01): same whole word match as the search

CLUSTER_REPRESENTATIVES_DIR = "cluster_representatives"

# Keywords to process when this script is run directly. Must match
# keywords already processed by build_cluster_representatives.py.
KEYWORDS = ["endometriosis", "covid", "asthma", "ketamine"]


def find_keyword_sentence_indices(sentences, keyword):
    """
    Return the indices of every sentence in `sentences` containing
    `keyword` as an exact whole word, case-insensitive.

    Parameters
    ----------
    sentences : list[str]
    keyword : str or list[str]
        CHANGE (2026-11-01): a list matches a sentence containing any of
        its forms.

    Returns
    -------
    list[int]
    """
    # CHANGE (2026-11-01): was rf"\b{re.escape(keyword)}\b". keyword_pattern
    # lets "(ABCD1)" match; re.ASCII makes \b treat letters like β the way
    # DuckDB's search does (βN-acetylhistamine was found by the search but
    # its sentence was not found here).
    forms = [keyword] if isinstance(keyword, str) else list(keyword)
    pattern = re.compile("|".join(f"(?:{keyword_pattern(form)})" for form in forms), re.IGNORECASE | re.ASCII)
    return [i for i, sentence in enumerate(sentences) if pattern.search(sentence)]


def select_anchor_sentence_index(sentences, keyword_sentence_indices, chunk_text):
    """
    Choose which keyword-containing sentence to center the context
    window on: prefer one that falls inside chunk_text (the text the
    representative's embedding was actually computed from), then the
    first such match. Falls back to the first keyword occurrence in
    the full abstract if none fall inside chunk_text.

    Parameters
    ----------
    sentences : list[str]
    keyword_sentence_indices : list[int]
        Indices into `sentences` where the keyword occurs, as returned
        by find_keyword_sentence_indices. Assumed non-empty.
    chunk_text : str
        The representative's winning chunk text.

    Returns
    -------
    int
        Index into `sentences` of the chosen anchor sentence.
    """
    indices_within_chunk = [
        i for i in keyword_sentence_indices if sentences[i] in chunk_text
    ]
    if indices_within_chunk:
        return indices_within_chunk[0]
    return keyword_sentence_indices[0]


def build_context_windows(abstract, chunk_text, keyword):
    """
    Build the intermediate (up to 3 sentences) and local (1 sentence)
    context windows for one representative row.

    Parameters
    ----------
    abstract : str
        Full abstract text.
    chunk_text : str
        The representative's winning chunk text.
    keyword : str or list[str]
        Keyword being searched for, or every form it was searched as.

    Returns
    -------
    tuple[str, str]
        (intermediate_context, local_context). Both are empty strings
        if the keyword cannot be located in any sentence of the
        abstract (should not occur, since the abstract matched the
        keyword search that produced it, but handled defensively).
    """
    sentences = sent_tokenize(abstract)
    keyword_sentence_indices = find_keyword_sentence_indices(sentences, keyword)

    if not keyword_sentence_indices:
        return "", ""

    anchor_idx = select_anchor_sentence_index(sentences, keyword_sentence_indices, chunk_text)

    local_context = sentences[anchor_idx]

    window_indices = [anchor_idx]
    if anchor_idx - 1 >= 0:
        window_indices.insert(0, anchor_idx - 1)
    if anchor_idx + 1 < len(sentences):
        window_indices.append(anchor_idx + 1)

    intermediate_context = " ".join(sentences[i] for i in window_indices)

    return intermediate_context, local_context


def add_context_windows_to_csv(keyword, cluster_dir=None, search_forms=None):
    """
    Load clusters_<keyword>.csv, add intermediate_context and
    local_context columns, and save it back to the same path.

    Parameters
    ----------
    keyword : str
    cluster_dir : str or None
        Directory containing clusters_<keyword>.csv. Defaults to
        CLUSTER_REPRESENTATIVES_DIR if not given.
    search_forms : list[str] or None
        CHANGE (2026-11-01): forms the windows are built around, e.g.
        ["protamine sulfate"] or ["(ABCD1)", "ABCD1"]. Defaults to [keyword].
    """
    forms = search_forms or [keyword]
    step_start = time.time()
    target_dir = cluster_dir if cluster_dir is not None else CLUSTER_REPRESENTATIVES_DIR
    csv_path = os.path.join(target_dir, f"clusters_{keyword}.csv")
    representatives_df = pd.read_csv(csv_path)

    intermediate_contexts = []
    local_contexts = []

    for _, row in representatives_df.iterrows():
        intermediate_context, local_context = build_context_windows(
            row["abstract"], row["chunk_text"], forms
        )
        intermediate_contexts.append(intermediate_context)
        local_contexts.append(local_context)

    representatives_df["intermediate_context"] = intermediate_contexts
    representatives_df["local_context"] = local_contexts

    missing = representatives_df[representatives_df["local_context"] == ""]
    if len(missing) > 0:
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: WARNING, {len(missing)} row(s) had no locatable keyword sentence:")
        print(missing[["cluster_id", "doc_id", "chunk_id"]])

    representatives_df.to_csv(csv_path, index=False)
    print(f"[{time.strftime('%H:%M:%S')}] {keyword}: context windows added ({time.time() - step_start:.1f}s)")


def main():
    """Run add_context_windows_to_csv for every keyword in KEYWORDS."""
    for keyword in KEYWORDS:
        add_context_windows_to_csv(keyword)


if __name__ == "__main__":
    main()