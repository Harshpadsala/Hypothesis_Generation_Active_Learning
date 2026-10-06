"""
run_evaluation_pipeline.py

Runs the full evaluation suite (relevancy, cited groundedness,
entire-context groundedness) for one or more keywords in a single
pass. Each check already covers both the intermediate and local
context levels internally, so this script does not loop over context
levels itself, it just drives the three checks per keyword.

For each keyword:
    1. Skip it if evaluation_results/results_<keyword>.json (the
       Stage 2 generation output) does not exist yet, rather than
       failing partway through a batch.
    2. Run all three checks, in order, against the already-loaded
       judge model.
    3. Print a short summary before moving to the next keyword.

The judge model is loaded once and reused across every keyword, since
loading it is the expensive part.

Output: RAG_Eval/relevancy_<keyword>.json,
        RAG_Eval/groundedness_whole_<keyword>.json,
        RAG_Eval/groundedness_entire_context_<keyword>.json
        (written by evaluation_suite.py itself, one set per keyword)

Run directly:

    python run_evaluation_pipeline.py

Edit the KEYWORDS list below to change which keywords are processed.
"""

import os
import gc

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import evaluation_suite as evalsuite

# Judge model, deliberately different from the models that generated
# the definitions being evaluated, so it isn't grading its own output.
JUDGE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# Keywords to process. Edit this list to change what gets evaluated,
# no command-line arguments needed.
KEYWORDS = ["iodine"]


def get_device():
    """Select the compute device for model inference.

    Returns
    -------
    str
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_judge(device):
    """Load the judge tokenizer and model once, pinned fully to `device`.

    Parameters
    ----------
    device : str

    Returns
    -------
    tuple
        (model, tokenizer)
    """
    print(f"Loading judge tokenizer and model ({JUDGE_MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL_ID,
        device_map={"": device},  # pin fully to one device, raise OOM rather than silently offload to CPU
        torch_dtype="auto",
        trust_remote_code=False,
    )
    print("Judge loaded.")
    return model, tokenizer


def unload_judge(model, device):
    """Free the judge model's GPU memory.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    device : str
    """
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def generation_results_exist(keyword):
    """Check whether Stage 2 generation output exists for `keyword`.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    bool
    """
    path = os.path.join(evalsuite.GENERATION_RESULTS_DIR, f"results_{keyword}.json")
    return os.path.exists(path)


def run_all_checks_for_keyword(keyword, model, tokenizer, device):
    """Run all three evaluation checks for one keyword.

    Parameters
    ----------
    keyword : str
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    device : str

    Returns
    -------
    dict
        relevancy_df, cited_groundedness_df, entire_context_groundedness_df.
    """
    relevancy_df = evalsuite.run_relevancy_check(keyword, model, tokenizer, device)
    cited_groundedness_df = evalsuite.run_whole_definition_groundedness_check(keyword, model, tokenizer, device)
    entire_context_groundedness_df = evalsuite.run_entire_context_groundedness_check(keyword, model, tokenizer, device)

    return {
        "relevancy_df": relevancy_df,
        "cited_groundedness_df": cited_groundedness_df,
        "entire_context_groundedness_df": entire_context_groundedness_df,
    }


def print_keyword_summary(keyword, results):
    """Print a short cross-check summary for one keyword.

    Parameters
    ----------
    keyword : str
    results : dict
        Output of run_all_checks_for_keyword.
    """
    relevancy_df = results["relevancy_df"]
    cited_df = results["cited_groundedness_df"]
    entire_df = results["entire_context_groundedness_df"]

    print(f"\n{'=' * 60}")
    print(f"SUMMARY: '{keyword}'")
    print(f"{'=' * 60}")

    for level_name in evalsuite.CONTEXT_LEVEL_COLUMNS:
        level_scores = relevancy_df.loc[relevancy_df["context_level"] == level_name, "score"].dropna()
        if len(level_scores) > 0:
            print(f"Relevancy ({level_name}): mean={level_scores.mean():.2f} (n={len(level_scores)})")

    valid_cited = cited_df["score"].dropna()
    if len(valid_cited) > 0:
        print(f"Cited groundedness: mean={valid_cited.mean():.2f} (n={len(valid_cited)})")

    valid_entire = entire_df["score"].dropna()
    if len(valid_entire) > 0:
        print(f"Entire-context groundedness: mean={valid_entire.mean():.2f} (n={len(valid_entire)})")

    fabricated_count = cited_df["missing_doc_ids"].apply(bool).sum()
    print(f"Fabricated citations: {fabricated_count}/{len(cited_df)} generations")


def main():
    """Run the full evaluation pipeline for every keyword in KEYWORDS."""
    device = get_device()
    print(f"Device selected: {device}")

    keywords_to_run = []
    for keyword in KEYWORDS:
        if generation_results_exist(keyword):
            keywords_to_run.append(keyword)
        else:
            print(f"Skipping '{keyword}': no results_{keyword}.json found in {evalsuite.GENERATION_RESULTS_DIR}/")

    if not keywords_to_run:
        print("No keywords with generation results found, nothing to evaluate.")
        return

    print(f"Evaluating {len(keywords_to_run)} keyword(s): {keywords_to_run}")

    model, tokenizer = load_judge(device)

    try:
        for keyword in keywords_to_run:
            print(f"\n{'#' * 60}")
            print(f"# Processing: '{keyword}'")
            print(f"{'#' * 60}")
            results = run_all_checks_for_keyword(keyword, model, tokenizer, device)
            print_keyword_summary(keyword, results)
    finally:
        # Always release GPU memory, even if a keyword's checks raise partway through.
        unload_judge(model, device)
        print("\nJudge model unloaded.")

    print(f"\nAll output saved under: {evalsuite.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
