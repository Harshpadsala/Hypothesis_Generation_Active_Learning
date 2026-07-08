# 🚀 Towards Hypothesis Prediction using Active Learning [[DePaul Research](https://drive.google.com/file/d/17-rAkKbAvTCTzBNMniW6QPe66BzO36h-/view?usp=sharing)]

## 🧠 **The Vision**  

Scientific progress relies on **hypothesis generation**—asking the right questions to explore the unknown. Our research aims to build an **AI-driven system** that can **predict, refine, and validate scientific hypotheses**, starting with **Material Science**. We use **active learning** to bridge the gap between **existing knowledge** and **emerging discoveries**.

The research follows two main directions:

1. **🧩 Structuring Knowledge** – Creating **hierarchical embeddings** to represent scientific concepts in a more structured way. This approach will allow AI to **reason** like a researcher and reduce the **black-box** nature of current systems.
  
2. **🎭 Hypothesis Prediction** – Training AI to **anticipate knowledge gaps** and suggest **scientific hypotheses**. This involves **fine-tuning language models** to understand research papers, detect gaps, and improve predictions over time.

> To get a detailed synopsis of the research, check out [this link](https://drive.google.com/file/d/17-rAkKbAvTCTzBNMniW6QPe66BzO36h-/view?usp=sharing).

#### [LLM Knowledge Tree Demo](https://drive.google.com/file/d/1SbmQ9ulhwpSOeBLk7izHLnAQu3MRwkcL/view?usp=sharing) - 
![Desktop 2025 09 23 - 13 16 11 01](https://github.com/user-attachments/assets/77e9278e-996d-4990-9f2e-5cd561ec2e92)

![image](https://github.com/user-attachments/assets/b650a66d-18e1-48fd-97dd-43fe8e650bb9)


---

## 🔀 **Project Structure & Branches**  

This repository is divided into multiple branches, each contributing to the broader research goal:

### 📚 **[MatSciBERT Fine-Tuning](https://github.com/Stark16/Hypothesis_Generation_Active_Learning/tree/matscibert)**  
This branch adapts **MatSciBERT**, a domain-specific language model, to generate **embeddings** for scientific statements. Two models are trained—one on papers till 2015, and the other till 2024. We then extract embeddings from specific layers of these models and use them to create a **feature space** for material science knowledge. This space is used to predict new patterns and validate them by comparing with the 2024 feature space. Our custom version of MatSciBERT is called **Semantic-KG-BERT**, as it is trained on a combination of the **[Semantic Scholar](https://www.semanticscholar.org/about)** dataset and **[MatKG](https://openreview.net/pdf?id=cR1iE6MQ1y)**.

### ⚡ **[Parallel Training Optimization](https://github.com/Stark16/Hypothesis_Generation_Active_Learning/tree/parallel_training)**  
Efficient training is key to large-scale hypothesis generation. This branch optimizes the **MatSciBERT pipeline** to achieve a **5× boost in training speed**. By restructuring the training pipeline, this enables faster and more effective learning, making the models more practical for real-world scientific research.

### 🌳 **[Feature Space (Hierarchical Embeddings)](https://github.com/Stark16/Hypothesis_Generation_Active_Learning/tree/feature_space)**  
This branch explores **hierarchical embeddings**, a novel approach where knowledge is structured in a **context-aware, tree-like** structure rather than high-dimensional space. This makes the AI’s reasoning more structured, allowing for **meaningful hypothesis prediction** by organizing scientific concepts based on their relationships and depth.

---

💡 **Together, these branches aim to build a system that can**:  
✔️ Understand **scientific concepts in context**  
✔️ Predict **missing links in knowledge**  

🚀 **This is just the beginning.** Future work will refine these models and extend them to other scientific fields. Feel free to explore any of the branches.

---

# Hierarchical Embedding Pipeline Guide

This section explains the overarching process and architecture of the codebase used for hypothesis generation via context-aware hierarchical embeddings. The central concept involves defining scientific keywords by building a tree of related concepts (Context Tree), extracting deep contextual embeddings for these concepts (Context Forest / Embedding Trees), and evaluating the output against analogy datasets (e.g., BATS).

---

## 1. High-Level Process Overview

The research flow consists of four primary stages.

### Stage 1: Context-Tree Creation

A purely text-based knowledge tree is generated for a given starting keyword. An LLM (Phi-3.5-mini-instruct) is prompted to define the target word and list related sub-keywords. These sub-keywords become branches. The model recursively queries these new branches up to a maximum depth using BFS, creating a hierarchy of related terms and definitions centered on the root keyword. One tree is generated per keyword and saved directly in the keyword's folder as `tree.json`.

### Stage 2: Embedding-Tree Creation

Once the text-based Context Tree is built, it is mapped to a continuous vector space. BERT (bert-base-uncased) ingests each node's definition text. Embeddings are extracted from 6 different layer strategies in a single forward pass:

| Strategy | Description |
|----------|-------------|
| `first` | Raw word embeddings (no transformer context) |
| `first_two` | Average of hidden layers 0–1 |
| `first_three` | Average of hidden layers 0–2 |
| `last` | Final transformer layer (layer 12) |
| `last_two` | Average of last 2 layers |
| `last_three` | Average of last 3 layers |

Each node in the tree is stored with key `keyword||parent` instead of just `keyword` — this preserves duplicate keywords that appear under different parents with different contextual meanings. For example, "water" under "aquarium" and "water" under "desert" get separate embeddings.

Output: 6 files per keyword (`embdng_tree_v2_*.json`), each containing all node embeddings for that layer strategy.

**Example `embdng_tree_v2_last.json` structure:**
```json
{
    "aquarium||None": {
        "data": [1, "An aquarium is a water-filled enclosure..."],
        "raw_enc": [[0.12, -0.45, 0.89, ...]]
    },
    "water||aquarium": {
        "data": [2, "Water is the primary medium..."],
        "raw_enc": [[0.33, 0.21, -0.54, ...], [0.31, 0.19, -0.52, ...]]
    }
}
```

Note: `raw_enc` is a list of vectors — one per occurrence of the keyword in its definition text. Multiple occurrences are preserved independently, not averaged.

### Stage 3: Final Weighted Embedding Aggregation

Each keyword's hierarchical tree contains nodes at different depths. Nodes closer to the root carry more semantic weight since they represent broader, more central concepts. The final embedding for a keyword is computed using a depth-weighted aggregation formula:

$$\text{final} = \frac{\displaystyle\sum_{\text{all nodes}} \frac{E_{\text{node}}}{\text{depth} + 1}}{\displaystyle\sum_{\text{all nodes}} \frac{1}{\text{depth} + 1}}$$

Key design decisions:
- **Depth weighting** — root node (depth=1) gets weight `1/2`, depth-2 nodes get `1/3`, etc.
- **Per-layer** — one final 768-dim vector is computed for each of the 6 layer strategies

Output: `final_embedding.json` saved next to `tree.json` in the keyword's folder.

**Example `final_embedding.json` structure:**
```json
{
    "aquarium": {
        "first":       [0.12, -0.45, 0.89, ...],
        "first_two":   [0.15, -0.41, 0.92, ...],
        "first_three": [0.14, -0.43, 0.90, ...],
        "last":        [0.21, -0.38, 0.85, ...],
        "last_two":    [0.19, -0.40, 0.87, ...],
        "last_three":  [0.18, -0.39, 0.88, ...]
    }
}
```

### Stage 4: Evaluation (BATS Analogy Test)

The Bigger Analogy Test Set (BATS) is used to evaluate the semantic properties of the final embeddings. For each word pair in a BATS file (e.g., male-female: `actor-actress`), the pipeline tests whether vector arithmetic holds:

$$\text{predicted\_actor} = \text{king} - \text{queen} + \text{actress}$$

The predicted vector is compared against all keyword embeddings using cosine similarity. The rank of the true keyword (`actor`) in the sorted similarity list is recorded. This is repeated for every pair against every other pair in the file, producing an N×N rank matrix. Lower rank = better performance.

Evaluation runs separately for each of the 6 layer strategies, enabling direct comparison of which BERT layer best captures analogical relationships.

---

## 2. Project Scripts and Their Dependencies

```
MAIN_context_tree_emb_pipeline.py       ← Entry point for embedding generation
    └── hierarchical_embedding_pipeline.py  ← Orchestrates full pipeline per keyword
        ├── context_tree_builder.py          ← LLM-based context tree generation
        └── hierarchical_emb_tree_builder.py ← BERT embedding extraction

compute_final_weighted_embeddings.py    ← Standalone: recompute final embeddings

MAIN_eval_pipeline.py                   ← Entry point for evaluation
    ├── files_check_before_evaluation.py ← Reports missing files before eval
    ├── Evaluate_BATS.py                 ← Builds N×N rank matrices
    └── summarise_BATS_results.py        ← Computes summary statistics
```

### `MAIN_context_tree_emb_pipeline.py`
Entry point for the embedding generation pipeline. Loops over a list of keywords, skips already-processed ones, calls the full pipeline per keyword, and generates an interactive time analysis plot.

### `hierarchical_embedding_pipeline.py`
Orchestrator for one keyword. Runs context tree generation (LLM), then embedding extraction (BERT), then final weighted embedding computation. Explicitly deletes the LLM model from GPU before loading BERT to avoid memory offloading on machines with limited VRAM.

### `context_tree_builder.py`
Manages interactions with Phi-3.5-mini-instruct. Implements BFS tree expansion, batch querying for speed, and saves `tree.json`, `lookup_table.json`, `conversation.json`, and `LOG_failed_responses.json` directly in the keyword folder (no run subfolders).

### `hierarchical_emb_tree_builder.py`
Houses the `HierarchEmbdTree` class. Loads `tree.json`, runs BERT in a single forward pass for all 6 layer strategies, stores each node as `keyword||parent` to handle duplicates, and saves 6 `embdng_tree_v2_*.json` files per keyword.

### `compute_final_weighted_embeddings.py`
Standalone script for computing or recomputing `final_embedding.json` for all keywords in `context_trees/`. Reads the 6 embedding files, applies the depth-weighted formula, and saves results. Useful when re-aggregating without rerunning the full pipeline.

### `Evaluate_BATS.py`
Loads BATS word pairs and `final_embedding.json` files, builds N×N rank matrices for all 6 layers, and saves crosstab (human-readable) and flat (machine-readable) CSVs. Skips already-complete files to allow resuming interrupted runs.

### `files_check_before_evaluation.py`
Validates that every keyword folder has all 8 required files (`tree.json`, 6 embedding files, `final_embedding.json`). Reports missing files but does not abort — missing keywords are simply skipped during evaluation.

### `summarise_BATS_results.py`
Reads flat evaluation CSVs, excludes self-pair diagonal entries, and computes mean, variance, standard deviation, and 5-point summary (min, Q1, median, Q3, max) per BATS file per layer. Saves per-category and top-level summary CSVs across all 4 BATS categories.

### `MAIN_eval_pipeline.py`
Entry point for the full evaluation pipeline. Runs all three evaluation steps in sequence: file validation, rank matrix generation, and summary statistics.

---

## 3. Detailed Execution Steps

### Step 1: `context_tree_builder.py` — Text Generation

1. `ContextTree` is initialized with a starting keyword, domain, and LLM.
2. `bfs()` starts at the root keyword, queries the LLM for a definition and sub-keywords.
3. `extract_info()` parses the `tech_words=[...]` list from the LLM response using regex.
4. New `Node` objects are created for each sub-keyword and added to the BFS queue.
5. Expansion stops when `depth_cap` is reached.
6. Tree is saved as `tree.json` directly in `output_trees/<domain>/<keyword>/`.

**Example `tree.json` structure:**
```json
{
    "aquarium": {
        "depth": 1,
        "response": "An aquarium is a water-filled enclosure designed to house aquatic life...",
        "children": {
            "water-filled enclosure": {
                "depth": 2,
                "response": "A water-filled enclosure is a sealed container...",
                "children": {}
            }
        }
    }
}
```

### Step 2: `hierarchical_emb_tree_builder.py` — Embedding Extraction

1. `load_json_tree()` reads `tree.json`.
2. `process_tree()` recursively walks all nodes.
3. For each node, `fetch_embedding()` calls `embed_texts()` which runs BERT once and returns all 6 layer tensors simultaneously.
4. `tokenize_and_find()` locates the keyword's token positions within the definition text.
5. Token embeddings at those positions are mean-pooled into a node vector.
6. Node is stored as `keyword||parent` key — preserving duplicates under different parents.
7. 6 JSON files are saved next to `tree.json`.

### Step 3: `hierarchical_embedding_pipeline.py` — Final Weighted Embedding

1. After BERT embeddings are generated, `_compute_final_embeddings()` reads all 6 layer files.
2. For each layer file, every node's `raw_enc` vectors are weighted by `1/(depth+1)`.
3. Each occurrence vector within a node contributes independently — no mean-pooling at any stage.
4. Weighted sum is normalized by total weight to produce one 768-dim vector per layer.
5. All 6 layer results are saved together in `final_embedding.json`.

### Step 4: `Evaluate_BATS.py` — BATS Analogy Evaluation

1. BATS txt file is loaded — one pair per line, first female variant only (e.g., `dad-mom`, not `mum`).
2. For each BATS file and layer, all keyword embeddings are loaded and L2-normalized.
3. For each pair `(male, female)` and every reference pair `(ref_male, ref_female)`:
   ```
   predicted_male = ref_male - ref_female + female
   ```
4. Cosine similarity search ranks all keywords by similarity to `predicted_male`.
5. Rank of the true `male` keyword is recorded in the N×N rank matrix.
6. Self-pairs (diagonal) are included — they should always return rank 1 as a sanity check.
7. Crosstab CSV (named rows/cols) and flat CSV (pair_id format) are saved per layer.

### Step 5: `summarise_BATS_results.py` — Summary Statistics

1. Flat CSVs are read for each BATS file and layer.
2. Diagonal entries (self-pairs) are excluded — they would artificially lower the mean.
3. Statistics computed: mean, variance, std, min, Q1, median, Q3, max.
4. Results saved at two levels:
   - Per category: `summary_<layer>.csv` and `summary_all_layers.csv`
   - Global: `summary_all_categories_<layer>.csv` and `summary_all_categories_all_layers.csv`

**Interpreting results:** Lower mean rank = better performance. A mean rank of 1 would mean the model perfectly predicts the target keyword every time.

---

## 4. Folder Structure

```
project/
├── BATS_3.0/                           ← BATS analogy dataset (4 categories, 10 files each)
├── output_trees/                       ← Generated context trees and embeddings
│   └── <domain>/
│       └── <keyword>/
│           ├── tree.json
│           ├── embdng_tree_v2_first.json
│           ├── embdng_tree_v2_first_two.json
│           ├── embdng_tree_v2_first_three.json
│           ├── embdng_tree_v2_last.json
│           ├── embdng_tree_v2_last_two.json
│           ├── embdng_tree_v2_last_three.json
│           ├── final_embedding.json
│           ├── lookup_table.json
│           ├── conversation.json
│           └── LOG_failed_responses.json
└── Evaluation_BATS/                    ← Evaluation results
    ├── summary_all_categories_*.csv    ← Top-level stats across all BATS categories
    └── <category>/
        ├── summary_*.csv
        └── <file_name>/
            ├── lookup_table.csv
            ├── eval_<layer>_crosstab.csv
            └── eval_<layer>_flat.csv
```

---

## 5. How to Run

### Prerequisites

```bash
conda env create -f environment.yml
conda activate research311
```

### Step 1 — Generate Context Trees and Embeddings

Edit the `__main__` block in `MAIN_context_tree_emb_pipeline.py`:

```python
PATH_output_dir = "output_trees/"
keywords = ['actor', 'actress', 'king', 'queen']   # keywords to process
domain = "male - female"                             # BATS file name

run(PATH_output_dir, domain, keywords, depth_cap=2)
```

Then run:

```bash
python MAIN_context_tree_emb_pipeline.py
```

This generates `tree.json`, 6 embedding files, and `final_embedding.json` for each keyword.

### Step 2 — (Optional) Recompute Final Weighted Embeddings

If you need to recompute `final_embedding.json` without regenerating trees:

```bash
python compute_final_weighted_embeddings.py
```

### Step 3 — Validate Pipeline Completeness

```bash
python files_check_before_evaluation.py
```

Reports any keywords missing required files. Fix any issues before running evaluation.

### Step 4 — Run Evaluation

```bash
python MAIN_eval_pipeline.py
```

This runs all 3 evaluation steps in sequence:
1. File validation report
2. N×N rank matrix generation for all BATS files and all 6 layers
3. Summary statistics (mean, variance, std, 5-point summary)

Results are saved in `Evaluation_BATS/`.

### Step 5 — Interpreting Results

Open any `summary_all_categories_all_layers.csv` in Excel or pandas. Sort by `mean` ascending — lower mean rank = better layer performance. Compare across layers to find which BERT layer strategy best captures analogical semantic relationships for your domain.