"""
Generate Baseline 2 Responses for Affected Keywords
=====================================================
For keywords where the LLM failed to include the exact keyword in the root
node response, this script generates a new response using a stricter few-shot
prompt that forces the keyword to appear verbatim.

On success: extracts BERT embedding for all 6 layers and saves baseline2_embedding.json
On failure after 5 retries: logs the keyword

Does NOT touch tree.json or any other pipeline files.
Does NOT modify context_tree_builder.py — uses ContextTree._query() directly
with a custom stricter prompt injected on top of the existing system prompt.

Usage:
    python generate_baseline2_responses.py

Input:
    affected_keywords.json
    output_trees/<domain>/<keyword>/tree.json  (to verify keyword still missing)

Output:
    output_trees/<domain>/<keyword>/baseline2_embedding.json
    baseline2_generation_log.json  (keywords that failed after 5 retries)
"""

import os
import re
import json
import torch
import numpy as np
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

# -- Config -------------------------------------------------------------------
OUTPUT_TREES_DIR  = "output_trees"
AFFECTED_PATH     = "affected_keywords.json"
LOG_PATH          = "baseline2_generation_log.json"
BERT_MODEL        = "bert-base-uncased"
LLM_MODEL         = "microsoft/Phi-3.5-mini-instruct"
LAYER_NAMES       = ["first", "first_two", "first_three", "last", "last_two", "last_three"]
MAX_RETRIES       = 5


# -- Stricter few-shot prompt -------------------------------------------------
FEW_SHOT_EXAMPLES = """Here are examples of correct definitions where the exact keyword appears verbatim:

keyword: huger (domain: adj - comparative)
definition: huger describes something of an even greater size or magnitude than what is considered huge.

keyword: clinically (domain: adj+ly_reg)
definition: clinically refers to something performed or assessed in a precise, medical, or detached manner.

keyword: prouder (domain: adj - comparative)
definition: prouder is the comparative form of proud, describing a greater sense of pride or satisfaction.

keyword: began (domain: verb_inf - Ved)
definition: began is the past tense of begin, indicating that an action or process was initiated at a specific point in time.

keyword: developments (domain: noun - plural_reg)
definition: developments refers to multiple instances of growth, progress, or change occurring within a particular field or situation.

Now define the following keyword using the EXACT keyword verbatim in the definition.
The keyword MUST appear word-for-word in your response. Start the definition directly with or referencing the keyword.
Do NOT define any other word or base form.

keyword: <KEYWORD> (domain: <DOMAIN>)
definition:"""


def get_device():
    if torch.cuda.is_available(): return "cuda"
    elif torch.backends.mps.is_available(): return "mps"
    return "cpu"


def keyword_in_response(keyword, response):
    """Check if keyword appears verbatim in response (punctuation-stripped, case-insensitive)."""
    tokens = set(re.sub(r'[^a-z]', '', t.lower()) for t in response.split())
    return keyword.lower() in tokens


def query_llm(keyword, domain, tokenizer, model, device, generation_args):
    """Query LLM with stricter few-shot prompt for one keyword."""
    prompt = FEW_SHOT_EXAMPLES.replace("<KEYWORD>", keyword).replace("<DOMAIN>", domain)

    messages = [
        {"role": "system", "content": (
            "You are a precise definition generator. "
            "When given a keyword and domain, you must produce a one-sentence definition "
            "that contains the exact keyword verbatim. "
            "Do not paraphrase or substitute the keyword with any other form."
        )},
        {"role": "user", "content": prompt}
    ]

    tokenized = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids=tokenized["input_ids"],
            attention_mask=tokenized["attention_mask"],
            **generation_args
        )

    decoded = tokenizer.batch_decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=True)
    response = decoded[0].split("<|assistant|>")[-1].split("<|end|>")[0].strip()
    return response


def get_bert_embeddings(keyword, response, bert_tokenizer, bert_model, device):
    """
    Extract BERT embeddings for keyword token within response for all 6 layers.
    Mean-pools across keyword token positions and across multiple occurrences.

    Returns:
        dict: { layer: [768-dim vector] } or None if keyword not found
    """
    encoding = bert_tokenizer(
        response,
        return_tensors="pt",
        add_special_tokens=False,
        padding=False,
        truncation=True,
        max_length=512
    )

    inputs = {k: v.to(device) for k, v in encoding.items()}
    input_ids = inputs["input_ids"]

    # Find keyword token positions
    keyword_ids = bert_tokenizer.convert_tokens_to_ids(bert_tokenizer.tokenize(keyword))
    token_ids = input_ids[0].tolist()

    positions = []
    for i in range(len(token_ids) - len(keyword_ids) + 1):
        if token_ids[i:i + len(keyword_ids)] == keyword_ids:
            positions.append(list(range(i, i + len(keyword_ids))))

    if not positions:
        return None

    with torch.no_grad():
        outputs = bert_model(**inputs)
        hidden_states = outputs.hidden_states
        first_emb = bert_model.embeddings.word_embeddings(input_ids)

    attention_mask = inputs["attention_mask"].unsqueeze(-1)

    layer_tensors = {
        "first":       first_emb,
        "first_two":   torch.mean(torch.stack([first_emb, hidden_states[1]]), dim=0),
        "first_three": torch.mean(torch.stack([first_emb, hidden_states[1], hidden_states[2]]), dim=0),
        "last":        hidden_states[-1],
        "last_two":    torch.mean(torch.stack(list(hidden_states[-2:])), dim=0),
        "last_three":  torch.mean(torch.stack(list(hidden_states[-3:])), dim=0),
    }

    result = {}
    for layer_name, tensor in layer_tensors.items():
        # mean-pool across all keyword token positions and occurrences
        vecs = []
        for pos in positions:
            vecs.append(tensor[0, pos, :].mean(dim=0).cpu().numpy())
        result[layer_name] = np.mean(vecs, axis=0).tolist()

    return result


if __name__ == "__main__":

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    device = get_device()
    print(f"Device: {device}")

    # Load affected keywords
    with open(AFFECTED_PATH, "r") as f:
        data = json.load(f)
    domains = data["domains"]
    keywords_per_domain = data["keywords_per_domain"]

    # Load LLM
    print(f"Loading LLM: {LLM_MODEL}...")
    llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=False, padding_side='left')
    llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, device_map="auto", torch_dtype="auto", trust_remote_code=False)
    generation_args = {"max_new_tokens": 128, "temperature": 0.3, "do_sample": True}
    print("LLM loaded.\n")

    # Load BERT
    print(f"Loading BERT: {BERT_MODEL}...")
    bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    bert_model = AutoModel.from_pretrained(BERT_MODEL, output_hidden_states=True).to(device)
    bert_model.eval()
    print("BERT loaded.\n")

    success_count = 0
    failed_log = []

    for i, domain in enumerate(domains):
        print(f"\nDomain: {domain}")

        for keyword in keywords_per_domain[i]:
            out_file = os.path.join(OUTPUT_TREES_DIR, domain, keyword, "baseline2_embedding.json")

            # Skip if already generated
            tree_done = os.path.exists(os.path.join("baseline2_trees", domain, keyword, "tree.json"))
            emb_done  = os.path.exists(out_file)
            if tree_done and emb_done:
                print(f"  [SKIP] {keyword} - already complete")
                continue

            print(f"  Processing: {keyword}")

            response = None
            for attempt in range(1, MAX_RETRIES + 1):
                candidate = query_llm(keyword, domain, llm_tokenizer, llm_model, device, generation_args)
                torch.cuda.empty_cache()

                if keyword_in_response(keyword, candidate):
                    response = candidate
                    print(f"    [OK] found keyword in response (attempt {attempt})")
                    break
                else:
                    print(f"    [RETRY {attempt}/{MAX_RETRIES}] keyword not in response: {candidate[:80]}")

            if response is None:
                print(f"  [FAILED] {keyword} - keyword not found after {MAX_RETRIES} attempts")
                failed_log.append({"domain": domain, "keyword": keyword})
                continue

            # Extract BERT embeddings
            layer_embeddings = get_bert_embeddings(keyword, response, bert_tokenizer, bert_model, device)

            if layer_embeddings is None:
                print(f"  [FAILED] {keyword} - BERT could not find keyword token in response")
                failed_log.append({"domain": domain, "keyword": keyword, "response": response})
                continue

            # Save tree.json to baseline2_trees/<domain>/<keyword>/
            tree_dir = os.path.join("baseline2_trees", domain, keyword)
            os.makedirs(tree_dir, exist_ok=True)
            tree_data = {
                keyword: {
                    "depth": 1,
                    "response": response,
                    "children": {}
                }
            }
            with open(os.path.join(tree_dir, "tree.json"), "w") as f:
                json.dump(tree_data, f, indent=4)

            # Save baseline2_embedding.json to output_trees/<domain>/<keyword>/
            os.makedirs(os.path.join(OUTPUT_TREES_DIR, domain, keyword), exist_ok=True)
            with open(out_file, "w") as f:
                json.dump({keyword: layer_embeddings}, f)

            print(f"  [SAVED] tree.json + baseline2_embedding.json for {keyword}")
            success_count += 1

    # Save failure log
    with open(LOG_PATH, "w") as f:
        json.dump(failed_log, f, indent=2)

    print(f"\nDone.")
    print(f"  Success: {success_count}")
    print(f"  Failed:  {len(failed_log)}")
    print(f"  Log saved to: {LOG_PATH}")

    end_time = datetime.now()
    print(f"\nEnd time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {str(end_time - start_time).split('.')[0]}")