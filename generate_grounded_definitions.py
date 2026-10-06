"""
generate_grounded_definitions.py

Generates one grounded definition per keyword at each of two context
levels (intermediate, local), using microsoft/Phi-3.5-mini-instruct.

Each definition includes a supporting_claims list (each claim tied to
a source doc_id) and a technical_keywords list: single-word domain
terms drawn from the generated definition sentence itself.

Input:  cluster_representatives/clusters_<keyword>.csv
        (must have intermediate_context and local_context columns)
Output: evaluation_results/results_<keyword>.json, one entry per
        context level

Run directly:

    python generate_grounded_definitions.py

Edit the KEYWORDS list below to change which keywords are processed.
"""

import os
import re
import gc
import json
import time

import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError
from transformers import AutoTokenizer, AutoModelForCausalLM

CLUSTER_REPRESENTATIVES_DIR = "cluster_representatives"
RESULTS_DIR = "evaluation_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Keywords to process. Edit this list to change what gets generated,
# no command-line arguments needed.
# KEYWORDS = ["endometriosis", "covid", "asthma", "ketamine"]
KEYWORDS = ["xanthinol"]

# Model used for generation.
MODEL_ID = "microsoft/Phi-3.5-mini-instruct"

# Maps a human-readable context level to its column in clusters_<keyword>.csv.
# "full" (whole abstract) is excluded: it exceeds available GPU memory
# at generation time regardless of model or advertised context window,
# so only these two levels are used.
CONTEXT_LEVELS = {
    "intermediate": "intermediate_context",
    "local": "local_context",
}

GENERATION_ARGS = {
    # Sized to hold a full GroundedDefinition JSON object, including
    # the technical_keywords and supporting_claims lists.
    "max_new_tokens": 2000,
    "temperature": 0.05,   # low temperature: stable, near-deterministic output
    "do_sample": True,     # minimal sampling retained even at low temperature
}

# Used only on retry, when the first attempt's definition didn't
# contain the keyword. Slightly higher temperature gives the model
# room to move away from whatever pattern produced the miss, rather
# than regenerating the same near-identical response.
RETRY_GENERATION_ARGS = {
    **GENERATION_ARGS,
    "temperature": 0.3,
}

# Number of additional attempts allowed if the keyword is missing from
# the definition. 1 means: first attempt, then one retry.
MAX_KEYWORD_RETRIES = 1


def get_device():
    """Select the compute device for model inference.

    Returns
    -------
    str
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(device):
    """Load MODEL_ID's tokenizer and model, pinned fully to `device`.

    device_map={"": device} pins the entire model to one device rather
    than the accelerate "auto" default, which can silently offload
    layers to CPU under memory pressure instead of raising an error;
    CPU-offloaded generation is roughly two orders of magnitude slower
    and the failure mode looks like a hang, not an error.

    Parameters
    ----------
    device : str

    Returns
    -------
    tuple
        (model, tokenizer)
    """
    print(f"Loading {MODEL_ID}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map={"": device},
        torch_dtype="auto",
        trust_remote_code=False,
    )

    print(f"[timing] LLM loading: {time.time() - start:.1f}s")
    if device == "cuda":
        print(f"  GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return model, tokenizer


def unload_model(model, device):
    """Release the model's GPU memory.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    device : str
    """
    start = time.time()
    model.to("cpu")
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print(f"[timing] LLM unloading: {time.time() - start:.1f}s")


# Structured output schema

class GroundedDefinition(BaseModel):
    """A keyword definition generated strictly from provided evidence,
    with the doc_ids that support it and a list of technical
    sub-keywords drawn from the definition sentence itself."""
    keyword: str = Field(
        ..., description="The exact keyword being defined, in the exact form given: no variants, expansions, abbreviations, capitalization changes, plurals, or possessives."
    )
    definition: str = Field(
        ..., description="Exactly one sentence, substantive (comparable to 4-5 shorter sentences worth of information compressed into one), in a formal scientific tone, based only on the evidence provided."
    )
    # Placed before supporting_claims: a variable-length list preceding
    # this field can reduce output fidelity on phi-3.5-mini.
    technical_keywords: list[str] = Field(
        default_factory=list,
        description="2 to 5 single-word technical or medical terms from the definition sentence that characterize the keyword, ordered most to least relevant. No phrases, no duplicates, no generic non-technical words, does not include the keyword itself."
    )
    supporting_claims: list[int] = Field(
        ..., description="doc_ids from the evidence that support the definition. Each must be one of the doc_ids given in the evidence. No more than 15."
    )


# Prompt design

SYSTEM_PROMPT = """You are a medical terminology expert. Your task is to write a precise, single-sentence definition of a given biomedical keyword, using ONLY the evidence text provided to you in the prompt. You have no access to any other knowledge and must not use any, even if you are confident it is factually correct.

Rules you always follow:

1. DEFINITION LENGTH AND STYLE
   - The definition must be exactly ONE sentence.
   - It should be a single, clear, well-formed sentence, substantive enough to convey the keyword's defining characteristics, but not an overloaded run-on with excessive clauses stapled together.
   - Do not pad the sentence with filler words purely to make it longer. Every clause must carry real information taken from the evidence.
   - Write in a formal, scientific tone, the way a clinical or biomedical reference text would.
   - Reuse specific terminology, mechanisms, and phrasing that actually appear in the evidence wherever possible, rather than substituting your own generic vocabulary. Precision and fidelity to the source language matter more than variety of wording.

2. STAY ON THE KEYWORD, NOT ON A SPECIFIC CASE
   - The definition must describe what the keyword IS in general, not what happened in one particular patient, case, study, or paper.
   - Evidence entries are often individual case reports or single-study abstracts. Do not describe a specific patient's presentation, a specific trial's results, a specific author's findings, or a specific outcome as if it were a general property of the keyword.
   - Only include a detail from a specific case if it reflects a general, defining characteristic of the keyword (e.g. a mechanism, a typical symptom, a standard classification), not an incidental fact about that one case.
   - Do not include incidental details from the evidence that are unrelated to defining the keyword itself, such as unrelated comorbidities, unrelated treatments mentioned in passing, citation or author information, or study logistics.

3. EXACT KEYWORD FORM (STRICT)
   The definition must use the keyword EXACTLY as given, in the exact same form, no variants, abbreviations, expansions, alternate capitalizations, plurals, or possessives. It must also be the sentence's subject, appearing at or near the very beginning, not mentioned only in passing later in the sentence.

   Start the definition with the keyword itself: "{keyword} is ......" (or "{keyword} refers to ......" if that reads more naturally).

   Apply this same strictness to whatever keyword you are given, never substitute a synonym, acronym expansion, or alternate spelling for it, even if that alternate form appears in the evidence itself.

4. GROUNDING
   - Base the definition strictly on the evidence provided. Do not add facts, context, or elaboration that is not present in the evidence, even if you know it to be true from other sources.
   - List, in supporting_claims, the doc_ids of every evidence entry that supports the definition. Each doc_id must be one you were actually given in the evidence. Never invent a doc_id. List no more than 15 doc_ids, choosing the strongest supporting evidence if more than 15 would apply.
   - If the evidence is contradictory across sources, write the definition in a way that reflects the most commonly supported view across the evidence, and do not silently pick one side without basis.

5. TECHNICAL KEYWORDS
   - List single-word technical or medical terms from the definition sentence you just wrote (not the evidence) that characterize the keyword: a mechanism, condition, disease, treatment, biological process, chemical/anatomical term, or medical application.
   - Do NOT include generic English words that could describe anything, not specific to medicine or science: no "part", "unit", "whole", "system", "component", "element", "size", "length", "degree", "amount", "type", "process", "result", "measurement", "assessment", "evaluation", "indicator", "factor", "characteristic", or similar structural/quantity words. If nothing in the definition is a genuine technical or medical term, return fewer than 5 rather than padding with generic words.
   - List at least 2 and no more than 5.
   - Single words only, no phrases. For a multi-word concept, extract its single most important word instead of dropping it (e.g. "blood pressure" -> "pressure", "iodine deficiency" -> "deficiency"). Hyphenated terms like "povidone-iodine" count as one word.
   - Order most to least relevant. No duplicates, no single characters, no the keyword itself.

6. OUTPUT FORMAT
   Output ONLY a single valid JSON object matching the required schema. No text before or after the JSON. No markdown code fences. No commentary.
"""


def build_user_prompt(keyword, evidence_rows):
    """Construct the user-turn prompt for one keyword given its evidence.

    Each evidence entry is tagged inline with its doc_id so the model
    can attribute claims to a specific source without ambiguity.

    Parameters
    ----------
    keyword : str
    evidence_rows : list[tuple[int, str]]
        (doc_id, text) pairs, one per representative, at whichever
        context level is being generated.

    Returns
    -------
    str
    """
    evidence_block = "\n\n".join(f"[doc_id={doc_id}] {text}" for doc_id, text in evidence_rows)

    # technical_keywords is placed before supporting_claims: a
    # variable-length list preceding a field can reduce output
    # fidelity on phi-3.5-mini.
    schema_hint = (
        '{"keyword": "...", "definition": "...", '
        '"technical_keywords": ["...", "..."], '
        '"supporting_claims": [123, 456]}'
    )

    max_claims_note = "supporting_claims must contain no more than 15 doc_ids."

    return f"""Keyword to define: {keyword}

Evidence (each entry tagged with its doc_id):

{evidence_block}

Return a single JSON object with exactly this shape:
{schema_hint}

All four fields (keyword, definition, technical_keywords, supporting_claims) are required. Do not omit any field, even if technical_keywords or supporting_claims is empty. {max_claims_note}
"""


def build_retry_user_prompt(keyword, evidence_rows, previous_definition):
    """Construct the user-turn prompt for a retry attempt, after the
    keyword was found missing from a first-attempt definition.

    Same evidence as build_user_prompt, with an added correction
    calling out the specific miss.

    Parameters
    ----------
    keyword : str
    evidence_rows : list[tuple[int, str]]
    previous_definition : str
        The definition that failed the keyword-presence check.

    Returns
    -------
    str
    """
    base_prompt = build_user_prompt(keyword, evidence_rows)
    correction = f"""

CORRECTION REQUIRED: your previous definition did not use "{keyword}" as its subject near the start of the sentence:
"{previous_definition}"

Rewrite the definition. The exact word "{keyword}" must be the sentence's subject, appearing at or near the very beginning (e.g. "{keyword} is ..." or "{keyword} refers to ..."), not mentioned only in passing later on. Do not substitute a synonym, abbreviation, expansion, or related term in its place."""
    return base_prompt + correction


def build_parse_failure_retry_prompt(keyword, evidence_rows):
    """Construct the user-turn prompt for a retry attempt after the
    previous attempt's output failed to parse as valid JSON entirely
    (no usable definition to quote back, unlike the keyword-missing
    retry case).

    Same evidence as build_user_prompt, with an added correction
    asking the model to keep the output short and valid, since
    unparseable output on this pipeline has been observed to result
    from the model running away into an unbounded list (notably
    supporting_claims) and never closing the JSON object.

    Parameters
    ----------
    keyword : str
    evidence_rows : list[tuple[int, str]]

    Returns
    -------
    str
    """
    base_prompt = build_user_prompt(keyword, evidence_rows)
    correction = """

CORRECTION REQUIRED: your previous response did not produce a single valid JSON object (it was cut off, malformed, or never closed). This is usually caused by an overly long supporting_claims list that never finishes.

Rewrite your response as ONE valid, complete JSON object matching the required schema. Keep supporting_claims short (no more than 15 doc_ids, fewer is fine) so the object closes properly. No text before or after the JSON, no markdown code fences."""
    return base_prompt + correction


def keyword_in_definition(keyword, definition, max_words=8):
    """Check whether `keyword` appears within the first `max_words`
    words of `definition`, case-insensitively. Anchored near the start
    rather than anywhere in the sentence, since the keyword is expected
    to be the definition's grammatical subject (see rule 3), not an
    incidental mention near the end. "covid", "Covid", "COVID",
    "covid-19", and "covid19" all count as a match.

    Parameters
    ----------
    keyword : str
    definition : str
    max_words : int

    Returns
    -------
    bool
    """
    if not definition:
        return False
    prefix = " ".join(definition.split()[:max_words]).lower()
    return keyword.lower() in prefix


# Technical keyword cleanup

# Generic English words that describe structure, quantity, or category
# rather than anything technical or medical. Not exhaustive, added to
# as new cases turn up; the prompt asks the model to avoid these too,
# this is the backstop for when it doesn't.
GENERIC_TERM_STOPLIST = {
    "part", "whole", "unit", "units", "system", "component", "components",
    "element", "elements", "size", "length", "degree", "amount",
    "measurement", "assessment", "evaluation", "indicator", "indicators",
    "process", "processes", "result", "results", "characteristic",
    "characteristics", "factor", "factors", "type", "types", "kind",
    "kinds", "matter", "property", "properties", "structure", "structures",
}


def clean_technical_keywords(raw_keywords, keyword, max_keywords=5):
    """Post-process the model's technical_keywords list: reduce any
    multi-word phrase to its last word instead of dropping it (so a
    phrase like "iodine deficiency disorders" becomes "disorders"
    rather than vanishing entirely), drop duplicates, single
    characters, the keyword itself, and generic non-technical words
    (GENERIC_TERM_STOPLIST), then cap the result at `max_keywords` (the
    prompt asks for at most 5, this enforces it regardless of what the
    model actually returns).

    Parameters
    ----------
    raw_keywords : list[str]
    keyword : str
        Excluded from the result regardless of casing.
    max_keywords : int

    Returns
    -------
    list[str]
    """
    cleaned = []
    for term in raw_keywords:
        term = term.strip().strip('"')
        if not term:
            continue
        words = term.split()
        if len(words) > 1:
            term = words[-1]  # reduce a multi-word phrase to its last word
        if len(term) <= 1:
            continue
        if term.lower() in GENERIC_TERM_STOPLIST:
            continue
        if term.lower() == keyword.lower():
            continue
        if term in cleaned:
            continue
        cleaned.append(term)
    return cleaned[:max_keywords]


# Generation and parsing

def extract_json_object(text):
    """Extract the first top-level JSON object from `text`, tolerating
    models that wrap output in markdown code fences despite instructions
    not to.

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


def _run_one_generation_attempt(model, tokenizer, device, user_prompt, generation_args):
    """Run a single generate-decode-parse attempt, no retry logic.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str
    user_prompt : str
    generation_args : dict

    Returns
    -------
    dict
        raw_response, parsed (GroundedDefinition or None), parse_error
        (str or None), generation_seconds (float or None).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    tokenized_chat = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)

    try:
        start = time.time()
        with torch.no_grad():
            output = model.generate(
                input_ids=tokenized_chat["input_ids"],
                attention_mask=tokenized_chat["attention_mask"],
                **generation_args,
            )
        generation_seconds = time.time() - start
    except torch.cuda.OutOfMemoryError as e:
        del tokenized_chat
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "raw_response": "",
            "parsed": None,
            "parse_error": f"OOM during generation ({e})",
            "generation_seconds": None,
        }

    decoded = tokenizer.batch_decode(output, skip_special_tokens=True)[0]
    prompt_text = tokenizer.batch_decode(tokenized_chat["input_ids"], skip_special_tokens=True)[0]
    raw_response = decoded[len(prompt_text):].strip()

    json_str = extract_json_object(raw_response)
    parsed = None
    parse_error = None

    if json_str is None:
        parse_error = "No JSON object found in response."
    else:
        try:
            parsed = GroundedDefinition.model_validate_json(json_str)
        except ValidationError as e:
            parse_error = str(e)

    return {
        "raw_response": raw_response,
        "parsed": parsed,
        "parse_error": parse_error,
        "generation_seconds": generation_seconds,
    }


def generate_grounded_definition(model, tokenizer, device, keyword, evidence_rows):
    """Run one (keyword, context level) combination end to end: build
    the prompt, generate, decode, parse into GroundedDefinition, clean
    technical_keywords, and verify the keyword actually appears in the
    definition.

    Retries up to MAX_KEYWORD_RETRIES times, with RETRY_GENERATION_ARGS,
    in two failure cases: the keyword missing from a successfully
    parsed definition (retried with a stricter, corrective prompt
    quoting the failed definition), or the response failing to parse
    as JSON at all (retried with a prompt asking for a shorter, valid
    JSON object). The last attempt's result (verified or not, parsed
    or not) is kept once retries are exhausted.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str
    keyword : str
    evidence_rows : list[tuple[int, str]]

    Returns
    -------
    dict
        raw_response : str
            Empty string if generation OOM'd before producing output.
        parsed : GroundedDefinition or None
            None if generation failed or output did not parse.
        parse_error : str or None
            Populated on OOM or parse failure; None on success.
        generation_seconds : float or None
            None if generation OOM'd before completing.
        keyword_verified : bool
            True if the final parsed definition contains the keyword.
        retries_used : int
            Number of retry attempts made beyond the first.
    """
    user_prompt = build_user_prompt(keyword, evidence_rows)
    result = _run_one_generation_attempt(model, tokenizer, device, user_prompt, GENERATION_ARGS)
    retries_used = 0

    while retries_used < MAX_KEYWORD_RETRIES:
        if result["parsed"] is None:
            # Parsing itself failed (e.g. the model ran away into an
            # unbounded list and never closed the JSON). Retry with a
            # prompt asking for a shorter, valid object rather than
            # giving up immediately.
            retry_prompt = build_parse_failure_retry_prompt(keyword, evidence_rows)
            result = _run_one_generation_attempt(model, tokenizer, device, retry_prompt, RETRY_GENERATION_ARGS)
            retries_used += 1
            continue
        if keyword_in_definition(keyword, result["parsed"].definition):
            break  # verified, no retry needed

        retry_prompt = build_retry_user_prompt(keyword, evidence_rows, result["parsed"].definition)
        result = _run_one_generation_attempt(model, tokenizer, device, retry_prompt, RETRY_GENERATION_ARGS)
        retries_used += 1

    keyword_verified = result["parsed"] is not None and keyword_in_definition(keyword, result["parsed"].definition)

    if result["parsed"] is not None:
        # Post-process technical_keywords: drop duplicates, single
        # characters, multi-word phrases, and the keyword itself.
        # Also enforce the supporting_claims cap defensively, since
        # prompt compliance alone isn't reliable.
        result["parsed"] = result["parsed"].model_copy(
            update={
                "technical_keywords": clean_technical_keywords(result["parsed"].technical_keywords, keyword),
                "supporting_claims": result["parsed"].supporting_claims[:15],
            }
        )

    result["keyword_verified"] = keyword_verified
    result["retries_used"] = retries_used
    return result


# Driver

def load_representatives(keyword):
    """Load the cluster representative CSV for one keyword.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    pandas.DataFrame
    """
    path = os.path.join(CLUSTER_REPRESENTATIVES_DIR, f"clusters_{keyword}.csv")
    return pd.read_csv(path)


def serialize_result(model_name, keyword, context_level, result):
    """Convert one generation result into a JSON-serializable dict.

    Parameters
    ----------
    model_name : str
    keyword : str
    context_level : str
    result : dict
        Output of generate_grounded_definition.

    Returns
    -------
    dict
    """
    return {
        "model": model_name,
        "keyword": keyword,
        "context_level": context_level,
        "raw_response": result["raw_response"],
        "parsed": result["parsed"].model_dump() if isinstance(result["parsed"], GroundedDefinition) else None,
        "parse_error": result["parse_error"],
        "generation_seconds": result["generation_seconds"],
        "keyword_verified": result["keyword_verified"],
        "retries_used": result["retries_used"],
    }


def run_keyword(keyword, model, tokenizer, device):
    """Generate definitions for one keyword at both context levels and
    save results_<keyword>.json.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    list[dict]
        Serialized results, one per context level.
    """
    keyword_start = time.time()
    representatives_df = load_representatives(keyword)
    model_name = "phi-3.5-mini"

    keyword_results = []
    for level_name, column in CONTEXT_LEVELS.items():
        print(f"[{keyword}] generating at context level '{level_name}'...")
        evidence_rows = list(zip(representatives_df["doc_id"], representatives_df[column].fillna("")))
        result = generate_grounded_definition(model, tokenizer, device, keyword, evidence_rows)

        status = "OK" if isinstance(result["parsed"], GroundedDefinition) else f"PARSE FAILED ({result['parse_error']})"
        if isinstance(result["parsed"], GroundedDefinition) and not result["keyword_verified"]:
            status += " (keyword still missing after retry)"
        elif result["retries_used"] > 0:
            status += f" (verified after {result['retries_used']} retry)"
        timing = f"{result['generation_seconds']:.1f}s" if result["generation_seconds"] is not None else "n/a (OOM)"
        print(f"  -> {status} in {timing}")

        keyword_results.append(serialize_result(model_name, keyword, level_name, result))

    output_path = os.path.join(RESULTS_DIR, f"results_{keyword}.json")
    with open(output_path, "w") as f:
        json.dump(keyword_results, f, indent=2)
    print(f"Saved {len(keyword_results)} results to {output_path}")
    print(f"[timing] Definition generation ('{keyword}', both context levels): {time.time() - keyword_start:.1f}s")

    return keyword_results


def main():
    """Run generation for every keyword in KEYWORDS, loading the model once."""
    device = get_device()
    print(f"Device selected: {device}")

    model, tokenizer = load_model_and_tokenizer(device)

    try:
        for keyword in KEYWORDS:
            print(f"\n{'=' * 60}")
            print(f"Processing: '{keyword}'")
            print(f"{'=' * 60}")
            run_keyword(keyword, model, tokenizer, device)
    finally:
        unload_model(model, device)
        print("\nModel unloaded.")


if __name__ == "__main__":
    main()