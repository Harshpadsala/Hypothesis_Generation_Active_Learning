"""
run_full_pipeline.py

Single entry point for taking a new keyword from nothing to fully
evaluated. Runs the four existing pipeline stages in order, without
changing any of their internals:

    1. build_cluster_representatives.build_representatives_csv
    2. add_context_windows.add_context_windows_to_csv
    3. generate_grounded_definitions.run_keyword
    4. run_evaluation_pipeline's check functions

Stages run keyword-by-keyword within stage 1 and 2 (cheap, no model
kept loaded), then stage-by-stage across all keywords for 3 and 4, so
each of those two heavier models (phi-3.5-mini for generation,
Qwen2.5-7B for judging) loads exactly once and is reused for every
keyword, rather than reloading per keyword.

A keyword that fails an earlier stage (no matches, no English
abstracts) is skipped in every later stage rather than causing the
whole run to fail, and the skip reason is reported in the final
summary.

If clusters_<keyword>.csv already exists (clustering already run for
that keyword), stage 1 is skipped for it entirely and only the context
window step runs, so this script is also safe to rerun after adding a
new keyword to KEYWORDS without re-clustering keywords already done.

Requires: corpus-wide chunk embeddings already built
(chunk_embeddings.duckdb), this script does not run that step.

Run directly:

    python run_full_pipeline.py

Edit the KEYWORDS list below to change which keywords are processed.
This is now the only place a new keyword needs to be added; the four
underlying scripts are still runnable on their own if you only need
one stage.

Edit RUN_EVALUATION to False to stop after generation (stages 1-3
only), e.g. while iterating on the generation prompt and not yet
wanting to spend judge-model time re-evaluating every change.
"""

import os

import build_cluster_representatives as build_reps
import add_context_windows as add_ctx
import generate_grounded_definitions as gen_def
import run_evaluation_pipeline as run_eval


# KEYWORDS = ["endometriosis", "covid", "asthma", "ketamine","iodine"]
KEYWORDS = ["covid"]

RUN_EVALUATION = True


def representatives_csv_exists(keyword):
    """Check whether clusters_<keyword>.csv already exists.

    Parameters
    ----------
    keyword : str

    Returns
    -------
    bool
    """
    path = os.path.join(build_reps.OUTPUT_DIR, f"clusters_{keyword}.csv")
    return os.path.exists(path)


def run_clustering_and_context_stage(keywords):
    """Run stages 1 and 2 (clustering + context windows) for every
    keyword. Cheap enough, and independent enough per call, that no
    model is kept loaded across this stage.

    If clusters_<keyword>.csv already exists, clustering is skipped
    entirely for that keyword and only add_context_windows_to_csv runs,
    since re-clustering is the expensive part and re-running it would
    throw away and rebuild work that's already done.

    Parameters
    ----------
    keywords : list[str]

    Returns
    -------
    list[str]
        Keywords that end this stage with a usable representatives CSV.
        Keywords with no matches or no English abstracts are excluded.
    """
    succeeded = []
    for keyword in keywords:
        print(f"\n{'#' * 60}")
        print(f"# Stage 1-2: '{keyword}'")
        print(f"{'#' * 60}")

        if representatives_csv_exists(keyword):
            print(f"clusters_{keyword}.csv already exists, skipping clustering.")
        else:
            representatives_df = build_reps.build_representatives_csv(keyword)
            if representatives_df is None:
                print(f"Skipping '{keyword}' for the rest of the pipeline: no representatives produced.")
                continue

        add_ctx.add_context_windows_to_csv(keyword)
        succeeded.append(keyword)

    return succeeded


def run_generation_stage(keywords):
    """Run stage 3 (grounded definition generation) for every keyword,
    loading phi-3.5-mini once and reusing it across all of them.

    Parameters
    ----------
    keywords : list[str]

    Returns
    -------
    list[str]
        Same list passed in; generation failures are recorded inside
        each keyword's results_<keyword>.json rather than raised, so
        every keyword that reaches this stage is considered attempted.
    """
    if not keywords:
        return keywords

    device = gen_def.get_device()
    model, tokenizer = gen_def.load_model_and_tokenizer(device)

    try:
        for keyword in keywords:
            print(f"\n{'#' * 60}")
            print(f"# Stage 3: '{keyword}'")
            print(f"{'#' * 60}")
            gen_def.run_keyword(keyword, model, tokenizer, device)
    finally:
        gen_def.unload_model(model, device)
        print("\nGeneration model unloaded.")

    return keywords


def run_evaluation_stage(keywords):
    """Run stage 4 (all three evaluation checks) for every keyword that
    has generation results, loading the judge model once and reusing
    it across all of them.

    Parameters
    ----------
    keywords : list[str]

    Returns
    -------
    list[str]
        Keywords actually evaluated (those with a results_<keyword>.json).
    """
    keywords_to_evaluate = []
    for keyword in keywords:
        if run_eval.generation_results_exist(keyword):
            keywords_to_evaluate.append(keyword)
        else:
            print(f"Skipping '{keyword}' in evaluation: no generation results found.")

    if not keywords_to_evaluate:
        return keywords_to_evaluate

    device = run_eval.get_device()
    model, tokenizer = run_eval.load_judge(device)

    try:
        for keyword in keywords_to_evaluate:
            print(f"\n{'#' * 60}")
            print(f"# Stage 4: '{keyword}'")
            print(f"{'#' * 60}")
            results = run_eval.run_all_checks_for_keyword(keyword, model, tokenizer, device)
            run_eval.print_keyword_summary(keyword, results)
    finally:
        run_eval.unload_judge(model, device)
        print("\nJudge model unloaded.")

    return keywords_to_evaluate


def main():
    """Run stages 1-3, and stage 4 if RUN_EVALUATION is True, for every
    keyword in KEYWORDS."""
    print(f"Running pipeline for {len(KEYWORDS)} keyword(s): {KEYWORDS}")
    print(f"Evaluation stage: {'on' if RUN_EVALUATION else 'off'}")

    clustered_keywords = run_clustering_and_context_stage(KEYWORDS)
    generated_keywords = run_generation_stage(clustered_keywords)

    evaluated_keywords = []
    if RUN_EVALUATION:
        evaluated_keywords = run_evaluation_stage(generated_keywords)

    print(f"\n{'=' * 60}")
    print("PIPELINE SUMMARY")
    print(f"{'=' * 60}")
    for keyword in KEYWORDS:
        if keyword not in clustered_keywords:
            status = "stopped after clustering (no representatives)"
        elif keyword not in generated_keywords:
            status = "stopped before generation"
        elif not RUN_EVALUATION:
            status = "generation complete (evaluation skipped)"
        elif keyword not in evaluated_keywords:
            status = "stopped before evaluation (no generation results)"
        else:
            status = "completed all four stages"
        print(f"  {keyword}: {status}")


if __name__ == "__main__":
    main()