"""
Evaluation suite for Stage 2 grounded definitions.

Three independent checks, all reference-free (no human-labeled ground
truth required), all using an LLM judge:

1. Retrieval relevancy      -- is a cluster representative, on its own,
                               relevant material for defining {keyword}?
                               Scored 1-5. Run at both context levels
                               (intermediate, local) independently, so
                               the two can be compared directly.

2. Cited groundedness       -- is the LLM-generated definition, as a
                               whole, actually supported by the specific
                               evidence its own supporting_claims cite?
                               First verifies each cited doc_id actually
                               exists among the keyword's representatives
                               (catches fabricated citations without a
                               judge call), then scores 1-5 whether the
                               definition is supported by the found
                               evidence. The judge is fed the definition
                               plus only the cited doc_ids' text (not
                               all 50 representatives), at whichever
                               context level the definition was
                               originally generated from.

3. Entire-context groundedness -- the same 1-5 groundedness question,
                               but the judge is fed the definition plus
                               ALL of the keyword's representatives at
                               that context level, not only the ones the
                               definition's claims cite. Surfaces
                               whether a definition is actually grounded
                               in the broader evidence pool even where
                               its own citations happen to be thin or
                               narrow.

Input:
    cluster_representatives/clusters_<keyword>.csv
    evaluation_results/results_<keyword>.json (Stage 2 generation output)

Output:
    RAG_Eval/relevancy_<keyword>.json
    RAG_Eval/groundedness_whole_<keyword>.json
    RAG_Eval/groundedness_entire_context_<keyword>.json

Run from a notebook:
    from evaluation_suite import (
        run_relevancy_check, run_whole_definition_groundedness_check,
        run_entire_context_groundedness_check,
    )
    relevancy_df = run_relevancy_check("asthma", judge_model, judge_tokenizer, DEVICE)
"""

import os
import re
import gc
import json

import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError

CLUSTER_REPRESENTATIVES_DIR = "cluster_representatives"
RESULTS_DIR = "RAG_Eval"
GENERATION_RESULTS_DIR = "evaluation_results"  # results_<keyword>.json location
os.makedirs(RESULTS_DIR, exist_ok=True)

# Maps a generation's context_level value (as stored in results_<keyword>.json)
# to the corresponding column in clusters_<keyword>.csv.
CONTEXT_LEVEL_COLUMNS = {
    "intermediate": "intermediate_context",
    "local": "local_context",
}

JUDGE_GENERATION_ARGS = {
    "max_new_tokens": 20000,  # generous ceiling; entire-context prompts can carry 50 representatives
    "temperature": 0.0,
    "do_sample": False,  # greedy: a judge should be deterministic and repeatable
}


# Shared helpers

def extract_json_object(text):
    """Extract the first top-level JSON object from `text`, tolerating
    markdown code fences.

    Parameters
    ----------
    text : str

    Returns
    -------
    str or None
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return None


def run_judge(model, tokenizer, device, system_prompt, user_prompt, schema_cls):
    """Run one judge call end to end: build the chat, generate, parse into
    the given Pydantic schema.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str
    system_prompt : str
    user_prompt : str
    schema_cls : type[pydantic.BaseModel]

    Returns
    -------
    dict
        raw_response : str
        parsed : schema_cls instance or None
        parse_error : str or None
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tokenized_chat = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)

    # Greedy decode; OOM here is treated as a per-call failure, not fatal
    # to the run, so one bad generation doesn't stop the whole check.
    try:
        with torch.no_grad():
            output = model.generate(
                input_ids=tokenized_chat["input_ids"],
                attention_mask=tokenized_chat["attention_mask"],
                **JUDGE_GENERATION_ARGS,
            )
    except torch.cuda.OutOfMemoryError as e:
        del tokenized_chat
        gc.collect()
        torch.cuda.empty_cache()
        return {"raw_response": "", "parsed": None, "parse_error": f"OOM ({e})"}

    # generate() returns prompt + completion together, so the prompt is
    # decoded separately and sliced off to isolate the model's own output.
    decoded = tokenizer.batch_decode(output, skip_special_tokens=True)[0]
    prompt_text = tokenizer.batch_decode(tokenized_chat["input_ids"], skip_special_tokens=True)[0]
    raw_response = decoded[len(prompt_text):].strip()

    json_str = extract_json_object(raw_response)
    if json_str is None:
        return {"raw_response": raw_response, "parsed": None, "parse_error": "No JSON object found in response."}

    try:
        parsed = schema_cls.model_validate_json(json_str)
        return {"raw_response": raw_response, "parsed": parsed, "parse_error": None}
    except ValidationError as e:
        return {"raw_response": raw_response, "parsed": None, "parse_error": str(e)}


def load_representatives(keyword):
    """Load a keyword's cluster representative CSV.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    pandas.DataFrame
    """
    path = os.path.join(CLUSTER_REPRESENTATIVES_DIR, f"clusters_{keyword}.csv")
    return pd.read_csv(path)


def load_generation_results(keyword):
    """Load a keyword's Stage 2 generation results.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    list[dict]
        Each dict has model, keyword, context_level, raw_response,
        parsed (dict or None), parse_error, generation_seconds.
    """
    path = os.path.join(GENERATION_RESULTS_DIR, f"results_{keyword}.json")
    with open(path) as f:
        return json.load(f)


def lookup_evidence_text(representatives_df, doc_id, context_column):
    """Look up the stored text for one doc_id at one context level.

    Parameters
    ----------
    representatives_df : pandas.DataFrame
    doc_id : int
    context_column : str

    Returns
    -------
    str or None
        None if doc_id is not among this keyword's representatives.
    """
    match = representatives_df[representatives_df["doc_id"] == doc_id]
    if len(match) == 0:
        return None
    return match.iloc[0][context_column]



# 1. Retrieval relevancy check

class RelevancyScore(BaseModel):
    """A 1-5 judgment of whether a single piece of retrieved evidence is
    relevant material for defining a keyword."""
    reason: str = Field(
        ..., description="One short sentence explaining the judgment, written before deciding the score."
    )
    score: int = Field(
        ..., ge=1, le=5,
        description="1 = not relevant at all, 5 = highly relevant. Whole numbers only."
    )


RELEVANCY_SYSTEM_PROMPT = """You are an evidence relevance judge. You are given a keyword and one piece of retrieved text. Score, on a scale of 1 to 5, how relevant this text is as material for defining the keyword.

Scoring guide:
5 - directly and substantially informative for defining the keyword (states a defining characteristic, mechanism, symptom, or classification)
4 - relevant, provides useful supporting information but not central to a core definition
3 - moderately relevant, some connection to the keyword but neither clearly informative nor clearly a passing mention
2 - barely relevant, keyword is mentioned only in passing with no informative content about it
1 - not relevant, keyword is absent or the text is about an unrelated topic

Explain your reasoning first, then assign the score based on that reasoning, not the other way around. Judge only relevance to defining the keyword, not writing quality, correctness, or completeness. Output ONLY a single valid JSON object matching the required schema. No text before or after the JSON. No markdown code fences. No commentary.
"""


def build_relevancy_prompt(keyword, evidence_text):
    """Construct the user-turn prompt for one relevancy judgment.

    Parameters
    ----------
    keyword : str
    evidence_text : str

    Returns
    -------
    str
    """
    schema_hint = '{"reason": "...", "score": <integer from 1 to 5>}'
    return f"""Keyword: {keyword}

Retrieved text:
{evidence_text}

Return a single JSON object with exactly this shape:
{schema_hint}
"""


def run_relevancy_check(keyword, model, tokenizer, device):
    """Run the retrieval relevancy check for every representative of one
    keyword, at both intermediate and local context levels.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
        Judge model, already loaded onto `device`.
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    pandas.DataFrame
        One row per (representative, context_level), with columns
        cluster_id, doc_id, context_level, score (1-5 or None), reason,
        parse_error.
    """
    representatives_df = load_representatives(keyword)

    results = []
    total = len(representatives_df) * len(CONTEXT_LEVEL_COLUMNS)
    counter = 0

    for _, row in representatives_df.iterrows():
        for level_name, column in CONTEXT_LEVEL_COLUMNS.items():
            counter += 1
            evidence_text = row[column]

            # Skip rather than send an empty prompt to the judge; recorded
            # explicitly so it's distinguishable from a real score of 1.
            if pd.isna(evidence_text) or not str(evidence_text).strip():
                results.append({
                    "cluster_id": row["cluster_id"], "doc_id": row["doc_id"],
                    "context_level": level_name, "score": None, "reason": None,
                    "parse_error": "Empty evidence text.",
                })
                continue

            judgment = run_judge(
                model, tokenizer, device, RELEVANCY_SYSTEM_PROMPT,
                build_relevancy_prompt(keyword, evidence_text), RelevancyScore,
            )

            results.append({
                "cluster_id": row["cluster_id"], "doc_id": row["doc_id"],
                "context_level": level_name,
                "score": judgment["parsed"].score if judgment["parsed"] else None,
                "reason": judgment["parsed"].reason if judgment["parsed"] else None,
                "parse_error": judgment["parse_error"],
            })

            if counter % 10 == 0 or counter == total:
                print(f"[{keyword}] relevancy: {counter}/{total} judgments complete")

    results_df = pd.DataFrame(results)
    output_path = os.path.join(RESULTS_DIR, f"relevancy_{keyword}.json")
    results_df.to_json(output_path, orient="records", indent=2)
    print(f"Saved {len(results_df)} relevancy judgments to {output_path}")

    print(f"\n=== Relevancy summary: '{keyword}' ===")
    for level_name in CONTEXT_LEVEL_COLUMNS:
        level_df = results_df[results_df["context_level"] == level_name]
        valid_scores = level_df["score"].dropna()
        if len(valid_scores) > 0:
            print(f"  {level_name}: mean={valid_scores.mean():.2f}, "
                  f"median={valid_scores.median():.1f}, n={len(valid_scores)}, "
                  f"failed={len(level_df) - len(valid_scores)}")
        else:
            print(f"  {level_name}: no valid scores")
    print()

    return results_df



# 2. Whole-definition groundedness check
#
# Verifies each cited doc_id exists among the keyword's representatives
# before scoring, then scores groundedness only against the doc_ids that
# were actually found.


class GroundednessScore(BaseModel):
    """A 1-5 judgment of whether a definition is supported by its own
    cited evidence."""
    reason: str = Field(..., description="One short sentence explaining the score, written before deciding the score.")
    score: int = Field(
        ..., ge=1, le=5,
        description="1 = not grounded at all, 5 = fully grounded in the cited evidence. Whole numbers only."
    )


# Shared by both groundedness checks (cited and entire-context); the
# judgment task is identical, only the evidence pool passed in differs.
GROUNDEDNESS_WHOLE_SYSTEM_PROMPT = """You are a groundedness judge. You are given a generated definition and a set of retrieved evidence for the same keyword. Score, on a scale of 1 to 5, how well the definition as a whole is supported by this evidence, and only this evidence.

Scoring guide:
5 - every part of the definition is directly supported by the evidence, no unsupported additions
4 - mostly supported, at most a minor detail is not directly traceable to the evidence
3 - partially supported, a mix of grounded and unsupported content
2 - mostly unsupported, only a small part of the definition traces to the evidence
1 - not supported at all, the definition contradicts or has no basis in the evidence

Do not judge whether the definition is well-written or complete, only whether it is supported by the given evidence. Output ONLY a single valid JSON object matching the required schema. No text before or after the JSON. No markdown code fences. No commentary.
"""


def build_whole_definition_prompt(keyword, definition, evidence_blocks):
    """Construct the user-turn prompt for a whole-definition groundedness
    check.

    Parameters
    ----------
    keyword : str
    definition : str
    evidence_blocks : list[tuple[int, str]]
        (doc_id, text) pairs for only the doc_ids actually cited by this
        definition's supporting_claims and confirmed present among the
        keyword's representatives.

    Returns
    -------
    str
    """
    evidence_text = "\n\n".join(f"[doc_id={doc_id}] {text}" for doc_id, text in evidence_blocks)
    schema_hint = '{"reason": "...", "score": <integer from 1 to 5>}'
    return f"""Keyword: {keyword}

Generated definition:
{definition}

Cited evidence (only the sources this definition's claims reference):
{evidence_text}

Return a single JSON object with exactly this shape:
{schema_hint}
"""


def run_whole_definition_groundedness_check(keyword, model, tokenizer, device):
    """Run the whole-definition groundedness check for every successfully
    parsed generation of one keyword.

    For each generation: first verifies which cited doc_ids actually
    exist among the keyword's representatives (a fabricated citation is
    caught here without a judge call), then feeds only the doc_ids that
    were found (at whichever context level the definition was generated
    from) to the judge for scoring.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    pandas.DataFrame
        One row per generation, with columns model, context_level,
        score (1-5 or None), reason, parse_error, num_cited_docs,
        num_docs_found, missing_doc_ids.
    """
    representatives_df = load_representatives(keyword)
    generations = load_generation_results(keyword)

    results = []
    scoreable = [g for g in generations if g.get("parsed") is not None]
    total = len(scoreable)
    counter = 0

    for gen in scoreable:
        counter += 1
        parsed = gen["parsed"]
        context_level = gen["context_level"]
        context_column = CONTEXT_LEVEL_COLUMNS.get(context_level)

        if context_column is None:
            results.append({
                "model": gen["model"], "context_level": context_level, "score": None,
                "reason": None, "parse_error": f"Unknown context_level '{context_level}'.",
                "num_cited_docs": None, "num_docs_found": None, "missing_doc_ids": None,
            })
            continue

        # Dedup, since more than one entry can repeat the same doc_id.
        cited_doc_ids = sorted(set(parsed["supporting_claims"]))

        # Doc_id existence verification: no judge call needed, a
        # fabricated citation is a plain lookup miss.
        evidence_blocks = []
        missing_doc_ids = []
        for doc_id in cited_doc_ids:
            text = lookup_evidence_text(representatives_df, doc_id, context_column)
            if text is not None:
                evidence_blocks.append((doc_id, text))
            else:
                missing_doc_ids.append(doc_id)

        if not evidence_blocks:
            results.append({
                "model": gen["model"], "context_level": context_level, "score": None,
                "reason": None, "parse_error": "None of the cited doc_ids were found in representatives.",
                "num_cited_docs": len(cited_doc_ids), "num_docs_found": 0,
                "missing_doc_ids": missing_doc_ids,
            })
            continue

        judgment = run_judge(
            model, tokenizer, device, GROUNDEDNESS_WHOLE_SYSTEM_PROMPT,
            build_whole_definition_prompt(keyword, parsed["definition"], evidence_blocks),
            GroundednessScore,
        )

        results.append({
            "model": gen["model"], "context_level": context_level,
            "score": judgment["parsed"].score if judgment["parsed"] else None,
            "reason": judgment["parsed"].reason if judgment["parsed"] else None,
            "parse_error": judgment["parse_error"],
            "num_cited_docs": len(cited_doc_ids), "num_docs_found": len(evidence_blocks),
            "missing_doc_ids": missing_doc_ids,
        })

        print(f"[{keyword}] whole-definition groundedness: {counter}/{total} complete")

    results_df = pd.DataFrame(results)
    output_path = os.path.join(RESULTS_DIR, f"groundedness_whole_{keyword}.json")
    results_df.to_json(output_path, orient="records", indent=2)
    print(f"Saved {len(results_df)} groundedness judgments to {output_path}")

    print(f"\n=== Groundedness summary: '{keyword}' ===")
    valid_scores = results_df["score"].dropna()
    if len(valid_scores) > 0:
        print(f"  score: mean={valid_scores.mean():.2f}, median={valid_scores.median():.1f}, n={len(valid_scores)}")
    # A generation lands here if any of its cited doc_ids failed lookup,
    # even if others were found and it still received a score.
    fabricated_rows = results_df[results_df["missing_doc_ids"].apply(lambda x: bool(x))]
    print(f"  {len(fabricated_rows)}/{len(results_df)} generations cite at least one doc_id not found among representatives")
    print()

    return results_df



# 3. Entire-context groundedness check
#
# Same 1-5 groundedness question as check 2, but scored against every
# representative at that context level, not only the ones the
# definition's own claims cite.


def run_entire_context_groundedness_check(keyword, model, tokenizer, device):
    """Run the entire-context groundedness check for every successfully
    parsed generation of one keyword.

    Unlike `run_whole_definition_groundedness_check`, evidence is not
    limited to the doc_ids the definition's own claims cite. Every one
    of the keyword's representatives at that context level is fed to
    the judge, so a definition can be scored against the full retrieved
    pool even where its own citations are narrow.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    pandas.DataFrame
        One row per generation, with columns model, context_level,
        score (1-5 or None), reason, parse_error, num_docs_used.
    """
    representatives_df = load_representatives(keyword)
    generations = load_generation_results(keyword)

    results = []
    scoreable = [g for g in generations if g.get("parsed") is not None]
    total = len(scoreable)
    counter = 0

    for gen in scoreable:
        counter += 1
        parsed = gen["parsed"]
        context_level = gen["context_level"]
        context_column = CONTEXT_LEVEL_COLUMNS.get(context_level)

        if context_column is None:
            results.append({
                "model": gen["model"], "context_level": context_level, "score": None,
                "reason": None, "parse_error": f"Unknown context_level '{context_level}'.",
                "num_docs_used": None,
            })
            continue

        # Every representative at this context level, regardless of
        # whether the definition's own claims cite it; this is the only
        # line that differs from the cited-only check above.
        evidence_blocks = [
            (row["doc_id"], row[context_column])
            for _, row in representatives_df.iterrows()
            if pd.notna(row[context_column]) and str(row[context_column]).strip()
        ]

        if not evidence_blocks:
            results.append({
                "model": gen["model"], "context_level": context_level, "score": None,
                "reason": None, "parse_error": f"No non-empty '{context_column}' text among representatives.",
                "num_docs_used": 0,
            })
            continue

        judgment = run_judge(
            model, tokenizer, device, GROUNDEDNESS_WHOLE_SYSTEM_PROMPT,
            build_whole_definition_prompt(keyword, parsed["definition"], evidence_blocks),
            GroundednessScore,
        )

        results.append({
            "model": gen["model"], "context_level": context_level,
            "score": judgment["parsed"].score if judgment["parsed"] else None,
            "reason": judgment["parsed"].reason if judgment["parsed"] else None,
            "parse_error": judgment["parse_error"],
            "num_docs_used": len(evidence_blocks),
        })

        print(f"[{keyword}] entire-context groundedness: {counter}/{total} complete")

    results_df = pd.DataFrame(results)
    output_path = os.path.join(RESULTS_DIR, f"groundedness_entire_context_{keyword}.json")
    results_df.to_json(output_path, orient="records", indent=2)
    print(f"Saved {len(results_df)} entire-context groundedness judgments to {output_path}")

    print(f"\n=== Entire-context groundedness summary: '{keyword}' ===")
    valid_scores = results_df["score"].dropna()
    if len(valid_scores) > 0:
        print(f"  score: mean={valid_scores.mean():.2f}, median={valid_scores.median():.1f}, n={len(valid_scores)}")
    print()

    return results_df