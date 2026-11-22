"""
generate_bl3_embeddings.py

Baseline 3: the root keyword as the corpus uses it. The mean SapBERT
embedding of the keyword in one sentence from each abstract that contains
it, with no definition and no tree.

For every root keyword with a context tree:
    1. Search: the abstracts containing the keyword, with the pipeline's
       search (build_word_index.index_doc_ids, whole word, ignoring case)
       for each of its search forms (build_context_tree.search_forms_for),
       doc_ids merged. More than MAX_ABSTRACTS: a random subset of
       MAX_ABSTRACTS, fixed seed (SEED), as cluster_keyword.get_matching_doc_ids
       does for clustering.
    2. Sentence: in each abstract, the first sentence (nltk sent_tokenize,
       as add_context_windows.py) that contains the keyword, matched with
       the search's own whole word pattern (build_word_index.keyword_pattern)
       for any search form. One sentence per abstract.
    3. Embedding, as baseline 2 (generate_embeddings.py) but for that
       sentence: no special tokens, the six layer strategies (LAYERS), the
       mean of the tokens that overlap the keyword's first match in the
       sentence. A sentence longer than MAX_TOKENS tokens is cut to a
       MAX_TOKENS window around the keyword.
    4. Mean: the vectors are summed as they are made and only the mean is
       kept; the per sentence vectors are thrown away.

Saved as context_trees/<root>/baseline3_embedding_sapbert.json:
    {"keyword", "model", "search_forms", "n_abstracts_matched", "n_abstracts_used",
     "n_sentences", "n_no_sentence", "n_cut", "embedding": {layer: [768 floats]}}
    n_abstracts_used: after the MAX_ABSTRACTS cap; n_sentences: sentences
    embedded (the mean is over these); n_no_sentence: abstracts in which no
    sentence matched (sentence splitting or matching differs from the
    search); n_cut: sentences cut to MAX_TOKENS.

Speed and memory:
    - The abstract texts are read for ABSTRACTS_PER_FETCH abstracts of
      several roots at once: each read scans English_Abstracts.duckdb
      (about 20 s, whether for 50 or 100,000 abstracts).
    - Sentences are found in parallel (N_PROCESSES).
    - Sentences are sorted by length and batched by token count
      (TOKENS_PER_BATCH, about 4 GB of GPU memory in fp32), about 1,300
      sentences per second on the RTX A5000.
    - Estimate (300 random roots, 2026-11-14): about 15.7M sentences in all,
      1.3% of roots at the cap; about 4 to 5 hours.

A root whose baseline3_embedding_sapbert.json exists is skipped, so a
stopped run continues where it stopped (set SKIP_EXISTING = False to
recompute every root).

Log: logs/bl3_embedding_log.csv, one row per root keyword.

Run directly (GPU, research311 environment):

    python generate_bl3_embeddings.py

Tested in embeddings/02_bl3_embedding_test.ipynb.

Author: Harsh Padsala
Date: 2026-11-14
"""

import json
import os
import re
import time
from multiprocessing import Pool

import duckdb
import numpy as np
import pandas as pd
import torch
from nltk.tokenize import sent_tokenize
from transformers import AutoModel, AutoTokenizer

from build_context_tree import CONTEXT_TREES_DIR, search_forms_for
from build_word_index import index_doc_ids, keyword_pattern
from cluster_keyword import ABSTRACTS_TABLE, ENGLISH_ABSTRACTS_DB_PATH, WORD_INDEX_DB_PATH
from generate_embeddings import LAYERS, MODEL_NAME, MODEL_TAG, log

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MAX_ABSTRACTS = 100_000  # abstracts per root keyword
SEED = 42  # random subset above MAX_ABSTRACTS, as cluster_keyword.get_matching_doc_ids
MAX_TOKENS = 256  # longer sentences are cut to this many tokens around the keyword
TOKENS_PER_BATCH = 32_768  # padded tokens per GPU batch
ABSTRACTS_PER_FETCH = 1_000_000  # abstracts read from the database in one scan (several roots)
N_PROCESSES = 32  # sentence finding
SKIP_EXISTING = True

ROOT_FILES = ["diseases.txt", "prep_drugs.txt"]
BASELINE3_FILE = f"baseline3_embedding_{MODEL_TAG}.json"
BL3_LOG_PATH = os.path.join("logs", "bl3_embedding_log.csv")


# Search and abstracts

def matching_doc_ids(con, keyword):
    """doc_ids of the abstracts containing any search form of `keyword`,
    and the number before the MAX_ABSTRACTS cap.

    Returns
    -------
    tuple[numpy.ndarray, int]
        (sorted doc_ids, at most MAX_ABSTRACTS; number matched)
    """
    forms, _ = search_forms_for(keyword)
    doc_ids = np.unique(np.concatenate([index_doc_ids(con, form, f"src.{ABSTRACTS_TABLE}") for form in forms]))
    n_matched = len(doc_ids)
    if n_matched > MAX_ABSTRACTS:
        doc_ids = np.sort(pd.Series(doc_ids).sample(n=MAX_ABSTRACTS, random_state=SEED).to_numpy())
    return doc_ids, n_matched


def connect_search():
    con = duckdb.connect(WORD_INDEX_DB_PATH, read_only=True)
    con.execute(f"ATTACH '{ENGLISH_ABSTRACTS_DB_PATH}' AS src (READ_ONLY)")
    return con


def fetch_abstracts(doc_ids):
    """{doc_id: abstract} for `doc_ids`, in one scan of the abstracts table."""
    wanted = pd.DataFrame({"doc_id": np.unique(np.asarray(doc_ids, dtype=np.int64))})
    con = duckdb.connect(ENGLISH_ABSTRACTS_DB_PATH, read_only=True)
    try:
        con.register("wanted_docs", wanted)
        df = con.execute(f"SELECT w.doc_id, w.abstract FROM wanted_docs m JOIN {ABSTRACTS_TABLE} w ON m.doc_id = w.doc_id").df()
    finally:
        con.close()
    return dict(zip(df["doc_id"].to_numpy(), df["abstract"]))


# Sentences

def sentence_pattern(keyword):
    """Whole word pattern for any search form, as add_context_windows.find_keyword_sentence_indices."""
    forms, _ = search_forms_for(keyword)
    return "|".join(f"(?:{keyword_pattern(form)})" for form in forms)


def first_keyword_sentence(args):
    """(sentence, (start, end) of the first match in it), or None.
    Takes one tuple (abstract, pattern) so it can run in a process pool."""
    abstract, pattern = args
    regex = re.compile(pattern, re.IGNORECASE | re.ASCII)
    if not isinstance(abstract, str) or not regex.search(abstract):
        return None
    for sentence in sent_tokenize(abstract):
        match = regex.search(sentence)
        if match:
            return sentence, match.span()
    return None


# Embedding

def keyword_token_windows(sentences, spans, tokenizer):
    """Token ids of each sentence (no special tokens) and the indices of
    the tokens that overlap the keyword; a sentence longer than MAX_TOKENS
    is cut to a MAX_TOKENS window around the keyword.

    Returns
    -------
    tuple[list[list[int]], list[list[int]], int]
        (token ids, keyword token indices, number of sentences cut).
        A sentence whose keyword covers no token is left out.
    """
    encoding = tokenizer(sentences, add_special_tokens=False, return_offsets_mapping=True)
    all_ids, all_keyword_tokens, n_cut = [], [], 0
    for ids, offsets, (start, end) in zip(encoding["input_ids"], encoding["offset_mapping"], spans):
        keyword_tokens = [i for i, (s, e) in enumerate(offsets) if s < end and e > start]
        if not keyword_tokens:
            continue
        if len(ids) > MAX_TOKENS:
            first = max(0, min(keyword_tokens[0] - MAX_TOKENS // 2, len(ids) - MAX_TOKENS))
            ids = ids[first:first + MAX_TOKENS]
            keyword_tokens = [i - first for i in keyword_tokens if first <= i < first + MAX_TOKENS]
            n_cut += 1
        all_ids.append(ids)
        all_keyword_tokens.append(keyword_tokens)
    return all_ids, all_keyword_tokens, n_cut


def embed_sentences_sum(all_ids, all_keyword_tokens, model, device):
    """Sum over sentences of the keyword vector per layer strategy.

    Sentences are sorted by length and batched by TOKENS_PER_BATCH. Within
    a batch, each sentence's keyword vector is the mean of its keyword
    tokens (weights 1 / number of keyword tokens), so the sum over the
    batch is one matrix product per layer; the strategies are means of
    layers, so they are means of the pooled layers.

    Returns
    -------
    dict[str, numpy.ndarray]
        {layer: (768,) float64 sum}
    """
    order = np.argsort([len(ids) for ids in all_ids], kind="stable")
    sums = {name: torch.zeros(model.config.hidden_size, dtype=torch.float64, device=device) for name in LAYERS}
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(all_ids[order[j]]) <= TOKENS_PER_BATCH:
            j += 1
        batch = order[i:j]
        length = len(all_ids[batch[-1]])
        input_ids = torch.zeros(len(batch), length, dtype=torch.long)
        attention_mask = torch.zeros(len(batch), length, dtype=torch.long)
        weights = torch.zeros(len(batch), length, dtype=torch.float32)
        for row, k in enumerate(batch):
            ids = all_ids[k]
            input_ids[row, :len(ids)] = torch.tensor(ids)
            attention_mask[row, :len(ids)] = 1
            weights[row, all_keyword_tokens[k]] = 1.0 / len(all_keyword_tokens[k])
        input_ids, attention_mask, weights = input_ids.to(device), attention_mask.to(device), weights.to(device)
        with torch.no_grad():
            hidden = model(input_ids=input_ids, attention_mask=attention_mask).hidden_states
            word = model.embeddings.word_embeddings(input_ids)  # lookup only, as the old 'first'

            def pooled(t):  # sum over the batch of each sentence's keyword token mean
                return torch.einsum("bl,bld->d", weights, t.float()).double()

            p_word, p1, p2 = pooled(word), pooled(hidden[1]), pooled(hidden[2])
            p10, p11, p12 = pooled(hidden[-3]), pooled(hidden[-2]), pooled(hidden[-1])
        sums["first"] += p_word
        sums["first_two"] += (p_word + p1) / 2
        sums["first_three"] += (p_word + p1 + p2) / 3
        sums["last"] += p12
        sums["last_two"] += (p11 + p12) / 2
        sums["last_three"] += (p10 + p11 + p12) / 3
        i = j
    return {name: s.cpu().numpy() for name, s in sums.items()}


def baseline3_embedding(keyword, doc_ids, n_matched, abstracts, model, tokenizer, device, pool):
    """Baseline 3 for one keyword from its doc_ids and the fetched abstracts.

    Returns
    -------
    dict
        The baseline3_embedding_sapbert.json entry; embedding is {} if no
        sentence was embedded.
    """
    forms, _ = search_forms_for(keyword)
    pattern = sentence_pattern(keyword)
    found = pool.map(first_keyword_sentence, [(abstracts.get(d), pattern) for d in doc_ids], chunksize=256)
    found = [f for f in found if f is not None]
    all_ids, all_keyword_tokens, n_cut = keyword_token_windows([s for s, _ in found], [span for _, span in found], tokenizer)
    embedding = {}
    if all_ids:
        sums = embed_sentences_sum(all_ids, all_keyword_tokens, model, device)
        embedding = {name: (sums[name] / len(all_ids)).tolist() for name in LAYERS}
    return {"keyword": keyword, "model": MODEL_NAME, "search_forms": forms, "n_abstracts_matched": int(n_matched),
            "n_abstracts_used": int(len(doc_ids)), "n_sentences": len(all_ids),
            "n_no_sentence": int(len(doc_ids) - len(all_ids)), "n_cut": n_cut, "embedding": embedding}


def load_roots():
    """Root keywords of ROOT_FILES that have a context tree, in file order."""
    roots = []
    for root_file in ROOT_FILES:
        with open(root_file) as f:
            roots += [line.strip() for line in f if line.strip()]
    roots = list(dict.fromkeys(roots))
    return [r for r in roots if os.path.exists(os.path.join(CONTEXT_TREES_DIR, r, "tree.json"))]


def main():
    run_start = time.time()
    roots = load_roots()
    todo = [r for r in roots if not (SKIP_EXISTING and os.path.exists(os.path.join(CONTEXT_TREES_DIR, r, BASELINE3_FILE)))]
    log(f"{len(roots):,} roots with a context tree; {len(roots) - len(todo):,} already have {BASELINE3_FILE}; "
        f"{len(todo):,} to do")

    # 1. search every root first (doc_ids only)
    searched = {}
    con = connect_search()
    try:
        for position, root in enumerate(todo, start=1):
            searched[root] = matching_doc_ids(con, root)
            if position % 500 == 0:
                log(f"search: {position:,} of {len(todo):,} roots, {(time.time() - run_start) / 60:.1f} min")
    finally:
        con.close()
    n_used = sum(len(ids) for ids, _ in searched.values())
    log(f"search: done, {n_used:,} abstracts to use, {sum(n > MAX_ABSTRACTS for _, n in searched.values())} roots at the "
        f"{MAX_ABSTRACTS:,} cap, {(time.time() - run_start) / 60:.1f} min")

    # 2. groups of roots whose abstracts are read in one scan
    groups, group, size = [], [], 0
    for root in todo:
        n = len(searched[root][0])
        if group and size + n > ABSTRACTS_PER_FETCH:
            groups.append(group)
            group, size = [], 0
        group.append(root)
        size += n
    if group:
        groups.append(group)

    pool = Pool(N_PROCESSES)  # started before the model is on the GPU, so the forked processes hold no CUDA state
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device).eval()
    log(f"{MODEL_NAME} on {device}; {len(groups)} groups of roots")

    rows = []
    done = 0
    try:
        for g, group in enumerate(groups, start=1):
            step = time.time()
            abstracts = fetch_abstracts(np.concatenate([searched[r][0] for r in group]))
            log(f"group {g} of {len(groups)}: {len(group)} roots, {len(abstracts):,} abstracts read ({time.time() - step:.0f}s)")
            for root in group:
                doc_ids, n_matched = searched[root]
                step = time.time()
                entry = baseline3_embedding(root, doc_ids, n_matched, abstracts, model, tokenizer, device, pool)
                saved = bool(entry["embedding"])
                if saved:
                    with open(os.path.join(CONTEXT_TREES_DIR, root, BASELINE3_FILE), "w") as f:
                        json.dump(entry, f)
                rows.append({k: entry[k] for k in ["keyword", "n_abstracts_matched", "n_abstracts_used",
                                                   "n_sentences", "n_no_sentence", "n_cut"]}
                            | {"saved": saved, "seconds": round(time.time() - step, 1)})
                done += 1
                if entry["n_abstracts_used"] >= 10_000 or not saved:
                    log(f"{root}: {entry['n_sentences']:,} sentences of {entry['n_abstracts_used']:,} abstracts "
                        f"({entry['n_abstracts_matched']:,} matched), saved: {saved}, {time.time() - step:.0f}s")
            del abstracts
            log(f"group {g} of {len(groups)} done; {done:,} of {len(todo):,} roots, "
                f"{(time.time() - run_start) / 3600:.2f} h")
    finally:
        pool.close()
        pool.join()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        bl3_log = pd.DataFrame(rows, columns=["keyword", "n_abstracts_matched", "n_abstracts_used", "n_sentences",
                                              "n_no_sentence", "n_cut", "saved", "seconds"])
        if os.path.exists(BL3_LOG_PATH) and SKIP_EXISTING:  # a continued run adds to the earlier rows
            earlier = pd.read_csv(BL3_LOG_PATH)
            bl3_log = pd.concat([earlier[~earlier["keyword"].isin(bl3_log["keyword"])], bl3_log], ignore_index=True)
        bl3_log.to_csv(BL3_LOG_PATH, index=False)
        log(f"baseline 3: {bl3_log['saved'].sum():,} roots saved in the log ({(~bl3_log['saved']).sum()} without a "
            f"sentence); log: {BL3_LOG_PATH}; total {(time.time() - run_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
