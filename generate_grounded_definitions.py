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

Author: Harsh Padsala
Updated: 2026-10-14 (retry logic: a third check for too few technical
keywords, a separate retry budget for each of the three checks, and a
printed reason for every retry; see CHANGE comments)
Updated: 2026-10-15 (log output reduced to timestamped one line messages:
model loaded, retries and their reason, definition generated, total)
Updated: 2026-10-15 (prompt size line before each generation, OOM named as the
retry reason instead of a parse failure)
Updated: 2026-10-15 (each evidence row cut to MAX_EVIDENCE_CHARS in the prompt)
Updated: 2026-10-16 (result also carries total_generation_seconds, all attempts added up)
Updated: 2026-10-17 (SYSTEM_PROMPT rule 5 reworded: technical keywords must be directly
related to the keyword being defined, at least 2 are always returned, and both
words of a related phrase may be listed as separate single words, and an organ
named in the definition is listed as a term)
Updated: 2026-10-16 (MAX_EVIDENCE_CHARS raised from 1500 to 2000)
Updated: 2026-10-16 (rule 5, generic words bullet and single words bullet shortened)
Updated: 2026-11-01 (output that fails to parse only because of junk inside
supporting_claims is kept with supporting_claims emptied; see drop_supporting_claims)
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
KEYWORDS = ["buyers"]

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

# Used only on retries (output that did not parse, keyword missing from
# the definition, or too few technical keywords). Slightly higher
# temperature gives the model room to move away from whatever pattern
# produced the miss, rather than regenerating the same near-identical
# response.
RETRY_GENERATION_ARGS = {
    **GENERATION_ARGS,
    "temperature": 0.3,
}

# CHANGE (2026-10-14): was MAX_KEYWORD_RETRIES = 1, one retry in total.
# Each of the three checks in generate_grounded_definition (output does
# not parse, keyword missing from the definition, too few technical
# keywords) now has its own budget of this many retries. A keyword that
# fails all three can therefore use up to 3 * MAX_RETRIES_PER_CHECK
# retries.
MAX_RETRIES_PER_CHECK = 2

# CHANGE (2026-10-14): a definition whose cleaned technical_keywords list
# (see clean_technical_keywords) has fewer entries than this is retried.
# The cleaned list is what becomes a tree node's children. The prompt
# text (SYSTEM_PROMPT rule 5 and the GroundedDefinition field description)
# still says "2 to 5", so change those too if this value changes.
MIN_TECHNICAL_KEYWORDS = 2

# CHANGE (2026-10-15): longest text of one evidence row sent to the model.
# A few rows (for example an abstract that is really a pasted reference list)
# can be tens of thousands of characters long, and one such prompt of about
# 28,000 tokens ran the GPU out of memory (keyword 'buyers'). Longer rows are
# cut to this many characters around the keyword's first occurrence. Only the
# prompt is shortened: clusters_<keyword>.csv keeps the full context text.
MAX_EVIDENCE_CHARS = 2000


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
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map={"": device},
        torch_dtype="auto",
        trust_remote_code=False,
    )

    gpu_note = f", {torch.cuda.memory_allocated() / 1e9:.2f} GB on the GPU" if device == "cuda" else ""
    print(f"[{time.strftime('%H:%M:%S')}] model loaded: {MODEL_ID} on {device}{gpu_note} ({time.time() - start:.1f}s)")

    return model, tokenizer


def unload_model(model, device):
    """Release the model's GPU memory.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    device : str
    """
    model.to("cpu")
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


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
        description="2 to 5 single-word technical or medical terms from the definition sentence that characterize the keyword and are directly related to it, ordered most to least relevant. No phrases, no duplicates, no generic non-technical words, does not include the keyword itself."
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
   - List single-word technical or medical terms from the definition sentence you just wrote (not the evidence) that characterize the keyword: a mechanism, condition, disease, treatment, biological process, chemical/anatomical term, or medical application. Every term must be directly related to the keyword and useful for explaining it.
   - Do NOT include generic English words that are not specific to medicine or science, such as "part", "unit", "system", "type", "process", "result", "factor". If nothing in the definition is a genuine technical or medical term, still return at least 2 terms closest in meaning to the keyword.
   - List at least 2 and no more than 5.
   - If the definition names the organ or body part the keyword affects or belongs to (for example "lung" for asthma), include that organ as one of the terms.
   - Single words only, no phrases. For a multi-word concept use its most important word (e.g. "blood pressure" -> "pressure"). If both words are directly related to the keyword, list each separately (e.g. keyword "heart", "oxygen pumping" -> "oxygen", "pumping"). Hyphenated terms like "povidone-iodine" count as one word.
   - Order most to least relevant. No duplicates, no single characters, no the keyword itself.

6. OUTPUT FORMAT
   Output ONLY a single valid JSON object matching the required schema. No text before or after the JSON. No markdown code fences. No commentary.
"""


def cap_evidence_text(text, keyword, max_chars=MAX_EVIDENCE_CHARS):
    """Return `text` cut to at most `max_chars` characters, as a window
    centered on the first whole word occurrence of `keyword` (the start
    of the text if the keyword is not found). Short text is returned unchanged.

    Parameters
    ----------
    text : str
    keyword : str
    max_chars : int

    Returns
    -------
    str
    """
    text = str(text)
    if len(text) <= max_chars:
        return text
    match = re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text, re.IGNORECASE)
    center = match.start() + len(keyword) // 2 if match else max_chars // 2
    start = max(0, min(center - max_chars // 2, len(text) - max_chars))
    return text[start:start + max_chars].strip()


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


def build_insufficient_keywords_retry_prompt(keyword, evidence_rows, previous_keywords):
    """Construct the user-turn prompt for a retry attempt after the
    previous attempt's technical_keywords list had fewer than
    MIN_TECHNICAL_KEYWORDS usable entries once cleaned (see
    clean_technical_keywords): either the model returned too few terms
    outright, or what it returned was mostly generic words, duplicates
    or the keyword itself, and cleanup stripped it below the minimum.

    Same evidence as build_user_prompt, with an added correction quoting
    back what it returned last time and re-stating the technical keyword
    constraints it did not satisfy.

    Parameters
    ----------
    keyword : str
    evidence_rows : list[tuple[int, str]]
    previous_keywords : list[str]
        The raw (before cleanup) technical_keywords list from the failing
        attempt, quoted back so the model sees exactly what fell short.

    Returns
    -------
    str
    """
    base_prompt = build_user_prompt(keyword, evidence_rows)
    previous_str = ", ".join(previous_keywords) if previous_keywords else "(empty list)"
    correction = f"""

CORRECTION REQUIRED: your previous technical_keywords list did not contain at least {MIN_TECHNICAL_KEYWORDS} usable technical or medical terms after cleanup:
{previous_str}

This happens when the list is too short, or when its entries are generic non-technical words (see the stoplist in rule 5: "part", "unit", "whole", "system", "component", "element", "size", "length", "degree", "amount", "type", "process", "result", "measurement", "assessment", "evaluation", "indicator", "factor", "characteristic", and similar), duplicates, or the keyword itself.

Rewrite technical_keywords so that it contains at least {MIN_TECHNICAL_KEYWORDS}, and up to 5, genuine single-word technical or medical terms drawn from your definition sentence: a mechanism, condition, disease, treatment, biological process, chemical or anatomical term, or medical application. An empty list or a list with fewer than {MIN_TECHNICAL_KEYWORDS} terms is not acceptable. If the definition itself does not contain enough genuine technical terms, revise the definition (while still following all the other rules) so that it does."""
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


def drop_supporting_claims(json_str):
    """Replace the supporting_claims list in `json_str` with an empty list.

    CHANGE (2026-11-01): the model sometimes copies citation text into
    supporting_claims, e.g. [26209797, 34. Pande AC, Crockatt J, ...],
    which makes the whole object invalid JSON and threw away a good
    definition and its technical_keywords (gabapentin, metabolome,
    malfunction). supporting_claims is the last field, so everything
    from its opening "[" to the last "]" in the object is replaced.

    Parameters
    ----------
    json_str : str

    Returns
    -------
    str or None
        The JSON text with "supporting_claims": [], or None if there is
        no supporting_claims list to replace.
    """
    replaced, n = re.subn(r'"supporting_claims"\s*:\s*\[.*\]', '"supporting_claims": []', json_str, flags=re.DOTALL)
    return replaced if n else None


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
        (str or None), generation_seconds (float or None),
        supporting_claims_dropped (bool, see drop_supporting_claims).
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
    supporting_claims_dropped = False

    if json_str is None:
        parse_error = "No JSON object found in response."
    else:
        try:
            parsed = GroundedDefinition.model_validate_json(json_str)
        except ValidationError as e:
            parse_error = str(e)
            # CHANGE (2026-11-01): keep keyword, definition and technical_keywords
            # when only supporting_claims is broken (see drop_supporting_claims).
            without_claims = drop_supporting_claims(json_str)
            if without_claims is not None:
                try:
                    parsed = GroundedDefinition.model_validate_json(without_claims)
                    parse_error = None
                    supporting_claims_dropped = True
                except ValidationError:
                    pass  # broken elsewhere too: keep the original error

    return {
        "raw_response": raw_response,
        "parsed": parsed,
        "parse_error": parse_error,
        "generation_seconds": generation_seconds,
        "supporting_claims_dropped": supporting_claims_dropped,
    }


def generate_grounded_definition(model, tokenizer, device, keyword, evidence_rows):
    """Run one (keyword, context level) combination end to end: build
    the prompt, generate, decode, parse into GroundedDefinition, clean
    technical_keywords, and verify the keyword actually appears in the
    definition.

    CHANGE (2026-10-14): after every attempt three checks run in this
    order, and the first one that fails triggers a retry with
    RETRY_GENERATION_ARGS:

        1. parse failure: the response did not parse as JSON at all
           (retried with a prompt asking for a shorter, valid JSON object);
        2. keyword missing: the keyword is not near the start of the
           parsed definition (retried with a corrective prompt quoting
           the failed definition);
        3. too few technical keywords: fewer than MIN_TECHNICAL_KEYWORDS
           survive clean_technical_keywords (retried with a prompt
           quoting back what the model returned).

    Each check has its own budget of MAX_RETRIES_PER_CHECK retries. Once
    the check that is failing has used its retries, the loop stops and
    the last attempt is kept as it is (verified or not, parsed or not,
    however many technical_keywords it ended up with); it does not move
    on to the later checks. Every retry prints which check triggered it.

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
            Total number of retry attempts made beyond the first, over
            all three checks.
    """
    n_cut = sum(len(str(text)) > MAX_EVIDENCE_CHARS for _, text in evidence_rows)
    evidence_rows = [(doc_id, cap_evidence_text(text, keyword)) for doc_id, text in evidence_rows]
    user_prompt = build_user_prompt(keyword, evidence_rows)
    # CHANGE (2026-10-15): prompt size is logged so a GPU out of memory error
    # can be traced to an unusually long prompt (one long context is enough).
    longest_chars = max((len(str(text)) for _, text in evidence_rows), default=0)
    print(
        f"[{time.strftime('%H:%M:%S')}] {keyword}: prompt {len(tokenizer(user_prompt)['input_ids']):,} tokens, "
        f"{len(evidence_rows)} contexts ({n_cut} cut to {MAX_EVIDENCE_CHARS:,} characters), "
        f"longest context {longest_chars:,} characters"
    )
    attempt_start = time.time()
    result = _run_one_generation_attempt(model, tokenizer, device, user_prompt, GENERATION_ARGS)
    total_generation_seconds = time.time() - attempt_start  # CHANGE (2026-10-16): all attempts added together
    retries_used = 0
    retries_by_check = {"parse failure": 0, "keyword missing": 0, "too few technical keywords": 0}

    while True:
        # Find the first check that fails for the current result.
        if result["parsed"] is None:
            check = "parse failure"
            detail = "GPU out of memory" if str(result["parse_error"]).startswith("OOM") else "the output was not valid JSON"
        elif not keyword_in_definition(keyword, result["parsed"].definition):
            check = "keyword missing"
            detail = "the keyword is not near the start of the definition"
        else:
            # Checked last, only once parsing succeeded and the keyword was
            # verified, since there is no point demanding more technical
            # keywords from a definition that is about to be thrown away
            # anyway. It checks the cleaned count, not the raw one: a raw
            # list can look long enough and still collapse below the
            # minimum once stoplist words, duplicates and the keyword
            # itself are stripped out, and the cleaned count is what
            # becomes a tree node's children.
            cleaned = clean_technical_keywords(result["parsed"].technical_keywords, keyword)
            if len(cleaned) >= MIN_TECHNICAL_KEYWORDS:
                break  # every check passes, no retry needed
            check = "too few technical keywords"
            detail = f"only {len(cleaned)} left after cleanup: {cleaned}"

        if retries_by_check[check] >= MAX_RETRIES_PER_CHECK:
            print(f"[{time.strftime('%H:%M:%S')}] {keyword}: no retries left for '{check}' ({detail}); keeping the last attempt.")
            break

        retries_by_check[check] += 1
        retries_used += 1
        print(
            f"[{time.strftime('%H:%M:%S')}] {keyword}: retry {retries_used} because of '{check}' ({detail}); "
            f"{retries_by_check[check]} of {MAX_RETRIES_PER_CHECK} for this check."
        )

        if check == "parse failure":
            retry_prompt = build_parse_failure_retry_prompt(keyword, evidence_rows)
        elif check == "keyword missing":
            retry_prompt = build_retry_user_prompt(keyword, evidence_rows, result["parsed"].definition)
        else:
            retry_prompt = build_insufficient_keywords_retry_prompt(
                keyword, evidence_rows, result["parsed"].technical_keywords
            )
        attempt_start = time.time()
        result = _run_one_generation_attempt(model, tokenizer, device, retry_prompt, RETRY_GENERATION_ARGS)
        total_generation_seconds += time.time() - attempt_start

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
    # CHANGE (2026-10-16): wall clock seconds of every attempt added together
    # (first attempt plus all retries), used by the keyword log in
    # build_context_tree.py. generation_seconds still means the last attempt only.
    result["total_generation_seconds"] = total_generation_seconds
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
        "supporting_claims_dropped": result.get("supporting_claims_dropped", False),  # CHANGE (2026-11-01)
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
        evidence_rows = list(zip(representatives_df["doc_id"], representatives_df[column].fillna("")))
        result = generate_grounded_definition(model, tokenizer, device, keyword, evidence_rows)

        status = "OK" if isinstance(result["parsed"], GroundedDefinition) else f"PARSE FAILED ({result['parse_error']})"
        if isinstance(result["parsed"], GroundedDefinition) and not result["keyword_verified"]:
            status += " (keyword still missing after retry)"
        elif result["retries_used"] > 0:
            status += f" (verified after {result['retries_used']} retry)"
        timing = f"{result['generation_seconds']:.1f}s" if result["generation_seconds"] is not None else "n/a (OOM)"
        print(f"[{time.strftime('%H:%M:%S')}] {keyword}: definition generated at '{level_name}' level, {status} ({timing})")

        keyword_results.append(serialize_result(model_name, keyword, level_name, result))

    output_path = os.path.join(RESULTS_DIR, f"results_{keyword}.json")
    with open(output_path, "w") as f:
        json.dump(keyword_results, f, indent=2)
    print(f"[{time.strftime('%H:%M:%S')}] {keyword}: done, total {time.time() - keyword_start:.1f}s")

    return keyword_results


def main():
    """Run generation for every keyword in KEYWORDS, loading the model once."""
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(device)

    try:
        for keyword in KEYWORDS:
            run_keyword(keyword, model, tokenizer, device)
    finally:
        unload_model(model, device)
        print(f"[{time.strftime('%H:%M:%S')}] model unloaded")


if __name__ == "__main__":
    main()