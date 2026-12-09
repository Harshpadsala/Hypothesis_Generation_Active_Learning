"""
regenerate_medical_definitions.py

Step 2 of the medical definition fix: a new definition, in the medical
sense only, for every non-root keyword whose current definition was
labelled generic by annotate_definition_domain.py. Run that script first.

For each generic keyword (most used in the trees first):
    1. Evidence: the same clustering context as its current definition,
       the intermediate_context rows of word_bank/<k>/clusters_<k>.csv,
       each cut to gen_def.MAX_EVIDENCE_CHARS around the keyword. No new
       search.
    2. Prompt: phi-3.5-mini (the model of every other definition) with the
       pipeline's system prompt plus rule 7, MEDICAL SENSE ONLY: use only
       the evidence entries about the medical or biomedical sense (one is
       enough), ignore the rest, mention no non-medical field. If no entry
       is medical, the model answers "NO_MEDICAL_EVIDENCE" instead of a
       definition. Rule 8, KEYWORD IN THE DEFINITION: the exact keyword is
       the subject, within the first words of the sentence. The user prompt starts with few-shot examples of
       ambiguous words defined in their medical sense (MEDICAL_EXAMPLES).
    3. Checks: the answer parses, the keyword (any search form) is in the
       first 8 words of the definition (rule 8), at least gen_def.MIN_TECHNICAL_KEYWORDS technical
       keywords remain after gen_def.clean_technical_keywords. A failed
       check is retried (up to MAX_RETRIES, temperature RETRY_TEMPERATURE)
       with a correction naming the failure. NO_MEDICAL_EVIDENCE is
       accepted at once: the keyword is skipped and flagged.
    4. Saved beside the current definition, which is not changed:
           word_bank/<k>/word_medical_definition.json
               {"keyword", "search_phrase", "search_forms", "definition",
                "medical_evidence", "keyword_verified", "children",
                "supporting_claims", "context_level_used", "model", "old_definition"}
               definition and children are null and [] when
               medical_evidence is false (no medical evidence).
           word_bank/<k>/generation_medical_<k>.json   every attempt

Trees and embeddings are not changed; post-processing is a separate step.

Status of each keyword (results CSV):
    defined              medical definition saved, keyword in it
    no_medical_evidence  the model found no medical entry; skipped and flagged
    keyword_missing      a definition, but the keyword is not in it after all retries
    too_few_children     a definition with fewer than MIN_TECHNICAL_KEYWORDS children
    no_definition        no attempt parsed

Output: medical_definitions/medical_definition_results.csv, one row per
keyword, written after every keyword. A keyword whose
word_medical_definition.json exists is skipped, so a stopped run continues
where it stopped.

Run directly (GPU, research311 environment):

    python regenerate_medical_definitions.py

Author: Harsh Padsala
Date: 2026-11-22
"""

import json
import os
import time

import pandas as pd
import torch
from pydantic import ValidationError

import build_context_tree as bct
import generate_grounded_definitions as gen_def

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # paths are relative to Stage2

MODEL_NAME = "phi-3.5-mini"
LABELS_PATH = os.path.join("medical_definitions", "definition_domain_labels.csv")
RESULTS_PATH = os.path.join("medical_definitions", "medical_definition_results.csv")
MEDICAL_FILE = "word_medical_definition.json"
NO_MEDICAL = "NO_MEDICAL_EVIDENCE"
MAX_RETRIES = 5  # retries per keyword after the first attempt
RETRY_TEMPERATURE = 0.7  # retries sample more freely so they do not repeat the failed answer
# As post_context_tree_Generateion_retries.py: a prompt just under 4,096
# tokens is trimmed, because phi-3.5-mini output that crosses 4,096 tokens degenerates.
SWITCH_TOKENS, OUTPUT_ROOM = 4096, 600

MEDICAL_SYSTEM_PROMPT = gen_def.SYSTEM_PROMPT + f"""
7. MEDICAL SENSE ONLY (STRICT)
   - The keyword can have several meanings, and the evidence mixes entries about medicine with entries about other fields (engineering, computing, physics, materials, business, and so on).
   - Define the keyword ONLY in its medical or biomedical sense: medicine, clinical care, disease, drugs, or the biology of living organisms.
   - First find the evidence entries that use the keyword in a medical or biomedical sense. Base the definition only on those entries and ignore every other entry completely. One medical entry is enough.
   - Do not mention any non-medical field, application or example in the definition.
   - supporting_claims lists only the doc_ids of the medical entries you used. technical_keywords are medical or biomedical terms only.
   - If NO evidence entry uses the keyword in a medical or biomedical sense, do not write a definition and do not use your own knowledge. Output exactly:
     {{"keyword": "<the keyword>", "definition": "{NO_MEDICAL}", "technical_keywords": [], "supporting_claims": []}}

8. KEYWORD IN THE DEFINITION (STRICT)
   - The exact keyword, as given, MUST appear word for word in the definition, as its subject, within the first words of the sentence: "<keyword> is ..." or "<keyword> refers to ...".
   - Do not replace it with a synonym, a related term, a longer phrase, a full name, a plural or another spelling, and do not start with a phrase such as "In a medical context" or "In medicine" before it.
   - A definition without the exact keyword is wrong, however good it is otherwise.
"""

# Ambiguous words in their medical sense: working word bank definitions
# (2026-11-22), none of them a keyword this script regenerates. Fixed text.
MEDICAL_EXAMPLES = (
    "keyword: shock\n"
    "definition: Shock refers to a critical condition that arises from an inadequate blood flow through the body's "
    "organs, often due to blood loss, infection, or severe allergic reaction, leading to organ failure.\n\n"
    "keyword: stroke\n"
    "definition: stroke is a sudden occurrence of neurological deficit due to a disturbance in the blood supply to the "
    "brain, often resulting in death or significant disability.\n\n"
    "keyword: depression\n"
    "definition: Depression is a mental health condition characterized by persistent sadness, loss of interest, and "
    "various physical and cognitive symptoms."
)
FEW_SHOT_BLOCK = ("Examples of correct definitions of words that also have non-medical meanings (electric shock, a "
                  "swimming stroke, an economic depression). Each one defines only the medical sense and uses the exact "
                  "keyword, as given, as the subject at the start of the sentence:\n\n" + MEDICAL_EXAMPLES +
                  "\n\nNow do the same for the keyword below, using only the medical evidence entries.\n\n")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def keyword_found(keyword, definition, max_words=8):
    """True if any search form of `keyword` is in the first `max_words`
    words of `definition` (rule 8: the keyword is the subject), ignoring
    case; as gen_def.keyword_in_definition, but for every search form."""
    if not isinstance(definition, str) or not definition.strip():
        return False
    prefix = " ".join(definition.split()[:max_words]).lower()
    forms, _ = bct.search_forms_for(keyword)
    return any(form and form.lower() in prefix for form in forms)


def is_no_medical(parsed):
    return parsed is not None and NO_MEDICAL in parsed.definition.upper().replace(" ", "_")


def medical_prompt(phrase, evidence, correction=None):
    """Few-shot block, the pipeline's evidence prompt, the medical reminder,
    and on a retry a correction naming what failed."""
    reminder = (f'\n\nDefine "{phrase}" in its medical or biomedical sense only, from the medical evidence entries only '
                f'(one is enough). As rule 8 says, start the definition with the exact keyword "{phrase}" as its subject. If no entry '
                f'is medical, answer with "{NO_MEDICAL}" as the definition, as rule 7 says.')
    if correction:
        reminder += f"\n\nRETRY: {correction}"
    return FEW_SHOT_BLOCK + gen_def.build_user_prompt(phrase, evidence) + reminder


def prompt_tokens(tokenizer, user_prompt):
    messages = [{"role": "system", "content": MEDICAL_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    return len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)["input_ids"])


def run_attempt(model, tokenizer, device, user_prompt, generation_args):
    """One generate and parse, as gen_def._run_one_generation_attempt but
    with MEDICAL_SYSTEM_PROMPT. Returns the same dict shape."""
    messages = [{"role": "system", "content": MEDICAL_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    chat = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                         return_dict=True).to(device)
    start = time.time()
    try:
        with torch.no_grad():
            output = model.generate(input_ids=chat["input_ids"], attention_mask=chat["attention_mask"], **generation_args)
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return {"raw_response": "", "parsed": None, "parse_error": f"OOM during generation ({e})",
                "generation_seconds": None, "supporting_claims_dropped": False}
    seconds = time.time() - start
    raw = tokenizer.decode(output[0, chat["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    json_str = gen_def.extract_json_object(raw)
    parsed, parse_error, dropped = None, None, False
    if json_str is None:
        parse_error = "No JSON object found in response."
    else:
        try:
            parsed = gen_def.GroundedDefinition.model_validate_json(json_str)
        except ValidationError as e:
            parse_error = str(e)
            without_claims = gen_def.drop_supporting_claims(json_str)
            if without_claims is not None:
                try:
                    parsed = gen_def.GroundedDefinition.model_validate_json(without_claims)
                    parse_error, dropped = None, True
                except ValidationError:
                    pass
    return {"raw_response": raw, "parsed": parsed, "parse_error": parse_error, "generation_seconds": seconds,
            "supporting_claims_dropped": dropped}


def failed_check(phrase, result):
    """(status, correction) of the first check that fails, or (None, None) if all pass."""
    parsed = result["parsed"]
    if parsed is None:
        return "no_definition", "Your previous answer was not one valid JSON object. Output ONLY the JSON object, keep it short."
    if is_no_medical(parsed):
        return None, None
    if not keyword_found(phrase, parsed.definition):
        start = " ".join(parsed.definition.split()[:4])
        return "keyword_missing", (f'Your previous definition started with "{start}" and did not contain the keyword '
                                   f'"{phrase}". Start the definition with "{phrase}", copied letter by letter.')
    children = gen_def.clean_technical_keywords(parsed.technical_keywords, phrase)
    if len(children) < gen_def.MIN_TECHNICAL_KEYWORDS:
        return "too_few_children", (f"Your previous technical_keywords {parsed.technical_keywords} left only "
                                    f"{len(children)} after removing generic words. List 2 to 5 single-word medical "
                                    f"terms from your definition.")
    return None, None


def generate_medical(model, tokenizer, device, phrase, evidence_rows):
    """Medical definition with retries. Returns (status, kept attempt, all attempts, evidence rows used, seconds)."""
    evidence = [(doc_id, gen_def.cap_evidence_text(text, phrase)) for doc_id, text in evidence_rows]
    n_tokens = prompt_tokens(tokenizer, medical_prompt(phrase, evidence))
    if SWITCH_TOKENS - OUTPUT_ROOM < n_tokens <= SWITCH_TOKENS:
        while len(evidence) > 1 and prompt_tokens(tokenizer, medical_prompt(phrase, evidence)) > SWITCH_TOKENS - OUTPUT_ROOM:
            evidence = evidence[:-1]

    attempts, kept, status, correction, seconds = [], None, "no_definition", None, 0.0
    for attempt in range(1 + MAX_RETRIES):
        args = gen_def.GENERATION_ARGS if attempt == 0 else {**gen_def.RETRY_GENERATION_ARGS, "temperature": RETRY_TEMPERATURE}
        result = run_attempt(model, tokenizer, device, medical_prompt(phrase, evidence, correction), args)
        seconds += result["generation_seconds"] or 0.0
        attempts.append(result)
        if result["parsed"] is not None:
            kept = result
        status, correction = failed_check(phrase, result)
        if status is None:
            status = "no_medical_evidence" if is_no_medical(result["parsed"]) else "defined"
            kept = result
            break
        if kept is not None and kept is not result:  # an earlier attempt parsed: report its failure, not this one's
            status = failed_check(phrase, kept)[0] or status
        log(f"{phrase}: attempt {attempt + 1} of {1 + MAX_RETRIES} failed ({status})")
    return status, kept or attempts[-1], attempts, len(evidence), seconds


def serialize(keyword, result, attempt):
    return {**gen_def.serialize_result(MODEL_NAME, keyword, "intermediate",
                                       {**result, "keyword_verified": keyword_found(keyword, result["parsed"].definition)
                                        if result["parsed"] else False, "retries_used": attempt}),
            "system_prompt": "MEDICAL_SYSTEM_PROMPT"}


def main():
    run_start = time.time()
    labels = pd.read_csv(LABELS_PATH)
    generic = labels[labels["label"] == "generic"].sort_values(["n_tree_nodes", "keyword"], ascending=[False, True])
    todo = [k for k in generic["keyword"] if not os.path.exists(os.path.join(bct.WORD_BANK_DIR, k, MEDICAL_FILE))]
    n_tree_nodes = dict(zip(generic["keyword"], generic["n_tree_nodes"]))
    log(f"{len(generic):,} generic keywords; {len(generic) - len(todo):,} already have {MEDICAL_FILE}; {len(todo):,} to do")

    earlier = pd.read_csv(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else pd.DataFrame()
    rows = earlier.to_dict("records")
    device = gen_def.get_device()
    model, tokenizer = gen_def.load_model_and_tokenizer(device)
    try:
        for i, keyword in enumerate(todo, start=1):
            folder = os.path.join(bct.WORD_BANK_DIR, keyword)
            search_forms, phrase = bct.search_forms_for(keyword)
            with open(os.path.join(folder, "definition.json")) as f:
                old_definition = json.load(f).get("definition")
            clusters = pd.read_csv(os.path.join(folder, f"clusters_{keyword}.csv"))
            evidence_rows = list(zip(clusters["doc_id"], clusters["intermediate_context"].fillna("")))

            status, kept, attempts, n_evidence, seconds = generate_medical(model, tokenizer, device, phrase, evidence_rows)
            parsed = kept["parsed"]
            medical = status != "no_medical_evidence"
            children = gen_def.clean_technical_keywords(parsed.technical_keywords, phrase)[:bct.MAX_CHILDREN] if parsed and medical else []
            entry = {"keyword": keyword, "search_phrase": phrase, "search_forms": search_forms,
                     "definition": parsed.definition if parsed and medical else None,
                     "medical_evidence": medical, "keyword_verified": status == "defined" or
                     (bool(parsed) and medical and keyword_found(phrase, parsed.definition)),
                     "children": children,
                     "supporting_claims": parsed.supporting_claims[:15] if parsed and medical else [],
                     "context_level_used": "intermediate", "model": MODEL_NAME, "old_definition": old_definition}
            with open(os.path.join(folder, f"generation_medical_{keyword}.json"), "w") as f:
                json.dump([serialize(keyword, a, n) for n, a in enumerate(attempts)], f, indent=2)
            with open(os.path.join(folder, MEDICAL_FILE), "w") as f:
                json.dump(entry, f, indent=2)

            rows.append({"keyword": keyword, "status": status, "n_tree_nodes": n_tree_nodes[keyword],
                         "definition": entry["definition"], "children": "|".join(children),
                         "n_supporting_claims": len(entry["supporting_claims"]), "attempts": len(attempts),
                         "evidence_rows": n_evidence, "seconds": round(seconds, 1), "old_definition": old_definition})
            pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
            log(f"{i} of {len(todo)} {keyword}: {status} after {len(attempts)} attempts ({seconds:.0f}s); "
                f"{str(entry['definition'])[:100]!r}; {(time.time() - run_start) / 3600:.2f} h")
    finally:
        gen_def.unload_model(model, device)

    results = pd.read_csv(RESULTS_PATH)
    log(f"done: {results['status'].value_counts().to_dict()}; results: {RESULTS_PATH}; "
        f"total {(time.time() - run_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
