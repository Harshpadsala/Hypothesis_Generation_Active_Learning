"""
Search for a keyword across the works table, then run three language
detectors on every matching abstract and report a language breakdown.
This is a pre-clustering quality check: abstracts detected as non-English,
or containing individual non-Latin-script words, should be reviewed before
they're fed into the clustering step.

Usage:
    python detect_language.py --keyword coronavirus
"""

import os
import re
import time
import argparse
import duckdb
import numpy as np
import pandas as pd


def _patch_numpy_for_fasttext():
    """
    The fasttext pip package (unmaintained) internally calls
    np.array(probs, copy=False), which NumPy 2.x rejects in this
    situation, raising ValueError. This wraps np.array so that specific
    call pattern falls back to np.asarray instead, without changing
    behavior for any other call in the script.
    """
    original_array = np.array

    def patched_array(*args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs.pop("copy")
            return np.asarray(*args, **kwargs)
        return original_array(*args, **kwargs)

    np.array = patched_array

SOURCE_DB_PATH = "/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/biology_medicine_openalex.duckdb"
FASTTEXT_MODEL_PATH = "lid.176.bin"  # download separately, see setup notes in the script docstring


def search_keyword(con, keyword):
    """
    Find every abstract containing the keyword as an exact whole word
    (case-insensitive), not a substring of a longer word.
    """
    pattern = rf"\b{re.escape(keyword)}\b"
    return con.execute(
        """
        SELECT doc_id, abstract
        FROM works
        WHERE regexp_matches(abstract, ?, 'i')
        """,
        [pattern],
    ).df()


def detect_with_langdetect(text):
    from langdetect import detect, LangDetectException
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def detect_with_langid(text):
    import langid
    lang, _score = langid.classify(text)
    return lang


def detect_with_fasttext(model, text):
    # fastText expects single-line input
    clean_text = text.replace("\n", " ")
    labels, _scores = model.predict(clean_text)
    return labels[0].replace("__label__", "")


def has_non_latin_word(text):
    """
    Flag abstracts containing at least one word with characters outside
    the basic Latin script (e.g. Cyrillic, CJK, Arabic). This can also
    flag accented Latin characters (e.g. café), which is a acceptable
    over-flag at this reporting stage, better to over-report and review
    than silently miss something.
    """
    for word in text.split():
        if any(ord(ch) > 127 for ch in word):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword", required=True)
    args = parser.parse_args()

    cache_path = f"language_report_{args.keyword}.csv"

    # If a previous run already got partway through (or all the way),
    # resume from that file instead of re-running finished stages.
    if os.path.exists(cache_path):
        matches_df = pd.read_csv(cache_path)
        print(f"Resuming from existing {cache_path} ({len(matches_df):,} rows)")
    else:
        con = duckdb.connect(SOURCE_DB_PATH, read_only=True)
        print(f"Searching for '{args.keyword}'...")
        search_start = time.time()
        matches_df = search_keyword(con, args.keyword)
        con.close()
        print(f"Found {len(matches_df):,} matching abstracts in {time.time() - search_start:.1f}s")

        if len(matches_df) == 0:
            print("No matches found, nothing to detect.")
            return

        # Save immediately so the (often slow, un-indexed) search never
        # has to be repeated even if a later stage crashes.
        matches_df.to_csv(cache_path, index=False)

    # ---- langdetect ----
    if "langdetect" not in matches_df.columns:
        print("\nRunning langdetect...")
        start = time.time()
        matches_df["langdetect"] = matches_df["abstract"].apply(detect_with_langdetect)
        print(f"  done in {time.time() - start:.1f}s")
        matches_df.to_csv(cache_path, index=False)
    else:
        print("langdetect already done, skipping")

    # ---- langid ----
    if "langid" not in matches_df.columns:
        print("Running langid...")
        start = time.time()
        matches_df["langid"] = matches_df["abstract"].apply(detect_with_langid)
        print(f"  done in {time.time() - start:.1f}s")
        matches_df.to_csv(cache_path, index=False)
    else:
        print("langid already done, skipping")

    # ---- fastText ----
    if "fasttext" not in matches_df.columns:
        _patch_numpy_for_fasttext()
        print("Loading fastText model...")
        import fasttext
        fasttext.FastText.eprint = lambda x: None  # silence a harmless warning fastText prints on load
        ft_model = fasttext.load_model(FASTTEXT_MODEL_PATH)

        print("Running fastText...")
        start = time.time()
        matches_df["fasttext"] = matches_df["abstract"].apply(lambda t: detect_with_fasttext(ft_model, t))
        print(f"  done in {time.time() - start:.1f}s")
        matches_df.to_csv(cache_path, index=False)
    else:
        print("fastText already done, skipping")

    # ---- word-level non-Latin flag ----
    if "has_non_latin_word" not in matches_df.columns:
        print("Checking for non-Latin words...")
        start = time.time()
        matches_df["has_non_latin_word"] = matches_df["abstract"].apply(has_non_latin_word)
        print(f"  done in {time.time() - start:.1f}s")
        matches_df.to_csv(cache_path, index=False)
    else:
        print("non-Latin word check already done, skipping")

    # ---- report ----
    print(f"\n{'=' * 60}")
    print(f"LANGUAGE REPORT for '{args.keyword}' ({len(matches_df):,} abstracts)")
    print(f"{'=' * 60}")

    for col in ["langdetect", "langid", "fasttext"]:
        print(f"\n{col} distribution:")
        print(matches_df[col].value_counts().to_string())

    non_latin_count = matches_df["has_non_latin_word"].sum()
    print(f"\nAbstracts with at least one non-Latin-script word: {non_latin_count:,} ({non_latin_count / len(matches_df):.1%})")

    all_three_agree_english = (
        (matches_df["langdetect"] == "en")
        & (matches_df["langid"] == "en")
        & (matches_df["fasttext"] == "en")
    )
    print(f"All three detectors agree 'English': {all_three_agree_english.sum():,} ({all_three_agree_english.mean():.1%})")

    print(f"\nFull results saved to {cache_path}")


if __name__ == "__main__":
    main()