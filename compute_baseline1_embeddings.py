"""
Compute Baseline 1 Embeddings
================================
Generates raw BERT embeddings for each keyword in isolation — no definition,
no context, no tree. Just the keyword string fed directly into BERT.

Layers: all 6 (first, first_two, first_three, last, last_two, last_three)
Pooling: mean-pool across all tokens of the keyword

Output per keyword folder:
    baseline1_embedding.json
    {
        "keyword": {
            "first":       [768-dim vector],
            "first_two":   [768-dim vector],
            "first_three": [768-dim vector],
            "last":        [768-dim vector],
            "last_two":    [768-dim vector],
            "last_three":  [768-dim vector]
        }
    }

This matches the structure of final_embedding.json so the eval pipeline
can be reused with minimal changes when comparing baselines.

Note: overwrites existing baseline1_embedding.json files (no skip logic).

Usage:
    python compute_baseline1_embeddings.py

Input structure:
    output_trees/
        <domain>/
            <keyword>/
                (keyword folder - name is the keyword)

Output (saved next to existing files in each keyword folder):
    output_trees/
        <domain>/
            <keyword>/
                baseline1_embedding.json   <- new output
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from datetime import datetime


# -- Config -------------------------------------------------------------------
CONTEXT_TREES_DIR = "output_trees"
BERT_MODEL = "bert-base-uncased"
LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]


def get_device():
    if torch.cuda.is_available(): return "cuda"
    elif torch.backends.mps.is_available(): return "mps"
    return "cpu"


def load_bert(model_name, device):
    """Load BERT tokenizer and model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(device)
    model.eval()
    return tokenizer, model


def get_all_layer_embeddings(keyword, tokenizer, model, device):
    """
    Feed keyword string into BERT and extract embeddings for all 6 layer strategies.
    Mean-pools across all tokens for each layer (handles multi-token keywords safely).

    Layer strategies match hierarchical_emb_tree_builder.py exactly:
        first       - raw word embeddings (no transformer context)
        first_two   - mean of raw word embeddings + output of transformer block 1
        first_three - mean of raw word embeddings + output of transformer block 1 + output of transformer block 2
        last        - final transformer layer (hidden_states[-1])
        last_two    - mean of last 2 transformer layers (hidden_states[-2:])
        last_three  - mean of last 3 transformer layers (hidden_states[-3:])

    Args:
        keyword (str): the keyword to embed
        tokenizer: BERT tokenizer
        model: BERT model
        device (str): cuda / mps / cpu

    Returns:
        dict: { layer_name: [768-dim vector as list] }
    """
    encoding = tokenizer(
        keyword,
        return_tensors="pt",
        add_special_tokens=False,  # no [CLS] / [SEP] - keyword only
        padding=False,
        truncation=True,
        max_length=512
    )

    inputs = {k: v.to(device) for k, v in encoding.items()}
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.hidden_states
        # raw word embeddings - no transformer context
        first_emb = model.embeddings.word_embeddings(input_ids)

    # attention_mask for mean pooling (all 1s since no padding, but kept for correctness)
    attention_mask = inputs["attention_mask"].unsqueeze(-1)  # (1, seq_len, 1)

    def mean_pool(tensor):
        """Mean-pool across token dimension -> (768,) as list."""
        # tensor shape: (1, seq_len, 768)
        pooled = tensor.masked_fill(attention_mask == 0, 0).sum(dim=1) / attention_mask.sum(dim=1)
        return pooled[0].cpu().numpy().tolist()

    layer_embeddings = {
        "first":       mean_pool(first_emb),
        # mean of raw word embeddings + output of transformer block 1
        "first_two":   mean_pool(torch.mean(torch.stack([first_emb, hidden_states[1]]), dim=0)),
        # mean of raw word embeddings + output of transformer block 1 + output of transformer block 2
        "first_three": mean_pool(torch.mean(torch.stack([first_emb, hidden_states[1], hidden_states[2]]), dim=0)),
        "last":        mean_pool(hidden_states[-1]),
        "last_two":    mean_pool(torch.mean(torch.stack(list(hidden_states[-2:])), dim=0)),
        "last_three":  mean_pool(torch.mean(torch.stack(list(hidden_states[-3:])), dim=0)),
    }

    return layer_embeddings


if __name__ == "__main__":

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    device = get_device()
    print(f"Device: {device}")
    print(f"Loading BERT model: {BERT_MODEL}")

    tokenizer, model = load_bert(BERT_MODEL, device)
    print("Model loaded.\n")
    print("Note: overwriting any existing baseline1_embedding.json files.\n")

    processed = 0
    errors = []

    for domain in sorted(os.listdir(CONTEXT_TREES_DIR)):
        domain_path = os.path.join(CONTEXT_TREES_DIR, domain)
        if not os.path.isdir(domain_path):
            continue

        print(f"Domain: {domain}")

        for keyword in sorted(os.listdir(domain_path)):
            keyword_path = os.path.join(domain_path, keyword)
            if not os.path.isdir(keyword_path):
                continue

            out_file = os.path.join(keyword_path, "baseline1_embedding.json")

            try:
                layer_embeddings = get_all_layer_embeddings(keyword, tokenizer, model, device)

                with open(out_file, "w") as f:
                    json.dump({keyword: layer_embeddings}, f)

                print(f"  [OK] {keyword}")
                processed += 1

            except Exception as e:
                print(f"  [ERROR] {keyword} - {e}")
                errors.append((keyword, str(e)))

    print(f"\nDone. Processed: {processed} | Errors: {len(errors)}")
    if errors:
        print("Errors:")
        for keyword, err in errors:
            print(f"  {keyword}: {err}")

    end_time = datetime.now()
    print(f"\nEnd time:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {str(end_time - start_time).split('.')[0]}")