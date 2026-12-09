# Stage 2: Grounded Context Trees and Keyword Embeddings

This stage represents a biomedical keyword by the way the scientific literature uses it. Each keyword is grounded in English OpenAlex abstracts, defined from that evidence alone, expanded into a context tree of related technical terms, and embedded with transformer encoders. The tree embedding is compared against three baselines that use less context.

**Author:** Harsh Padsala | **Advisor:** Dr. Jamshid Sourati | DePaul University

## Contents

1. [Setup](#setup)
2. [Pipeline, step by step](#pipeline-step-by-step)
3. [Methodology](#methodology)
4. [Outputs](#outputs)

---

## Setup

1. **Environment.** Python 3.11 and a CUDA 12 GPU.

   ```bash
   conda env create -f requirements.yml
   conda activate research311
   ```

2. **Proxy.** On the DePaul network, set it before downloading models.

   ```bash
   export http_proxy=http://proxy.is.depaul.edu:3128
   export https_proxy=http://proxy.is.depaul.edu:3128
   ```

3. **Source corpus.** `biology_medicine_openalex.duckdb` (table `works`, 34.7M abstracts), at
   `/home/jsourati/embeddings/Hypothesis_Generation_Active_Learning/search_pipeline/`. It is only read.

4. **Models.** Downloaded from Hugging Face on first use: `all-MiniLM-L6-v2`, `microsoft/Phi-3.5-mini-instruct`,
   `Qwen/Qwen2.5-7B-Instruct`, `cambridgeltl/SapBERT-from-PubMedBERT-fulltext`, `bert-base-uncased` and
   `FremyCompany/BioLORD-2023`.

5. **Single keyword.** `keyword_pipeline.ipynb` runs Steps 4 to 6 for one keyword from start to finish. It needs the
   files built in Steps 1 to 3 and writes everything to the folder it runs in.

---

## Pipeline, step by step

The steps are listed in the order they were run. Every script is run directly with `python <script>.py`.

| Step | Script | Output |
|---|---|---|
| 1. English corpus | `detect_language_full.py`, then `load_english_only_abstracts_database.py` | `English_Abstracts.duckdb` |
| 2. Chunk embeddings | `embed_abstracts_chunked.py`, then `parquet_to_english_numpy_embeddings.py` | `english_chunk_embeddings/` |
| 3. Word index | `build_word_index.py` | `word_index.duckdb` |
| 4. Context trees | `build_context_tree.py` (roots from `diseases.txt` and `prep_drugs.txt`) | `word_bank/`, `context_trees/` |
| 5. Keyword retries | `post_context_tree_Generateion_retries.py` | updated `word_bank/`, `context_trees/` |
| 6. Embeddings | see below | `*_embedding_*.json` in `context_trees/` |
| 7. Medical definitions | see below | `medical_word_bank/`, `medical_context_trees/` |
| 8. Definition evaluation | `run_evaluation_pipeline.py` (uses `evaluation_suite.py`) | `RAG_Eval/` |

**Step 4** calls the per-keyword stages for every keyword it meets: `cluster_keyword.py` and
`build_cluster_representatives.py` (retrieval and clustering), `add_context_windows.py` (evidence windows) and
`generate_grounded_definitions.py` (definition).

**Step 6, embeddings.** Each model produces baseline 1, baseline 2, baseline 3, the full tree embedding and the
depth 2 tree embedding.

| Model | Scripts |
|---|---|
| SapBERT | `generate_embeddings.py`, `generate_bl1_bl2_embeddings.py`, `generate_bl3_embeddings.py`, `generate_level2_embeddings.py` |
| BERT | `generate_bert_embeddings.py`, `generate_level2_embeddings_bert.py` |
| BioLORD-2023 | `generate_biolord_embeddings.py`, `generate_bl3_embeddings_biolord.py` |

**Step 7, medical definitions.**

1. `annotate_definition_domain.py`: labels each non-root definition as strictly medical or generic.
2. `regenerate_medical_definitions.py`: redefines the generic keywords in their medical sense only.
3. `build_medical_trees.py`: builds the medical word bank and medical context trees from the saved definitions.
4. `generate_biolord_meanpool_embeddings.py` and `generate_bl3_embeddings_biolord_meanpool.py`: mean pooled BioLORD-2023
   embeddings of the medical trees.

---

## Methodology

### Corpus

The source corpus contains 34,713,902 biology and medicine abstracts from OpenAlex. An abstract is kept only when three
independent language identifiers (langdetect, langid and fastText) agree that it is English, which leaves 32,075,142
abstracts (92.4%). Each abstract is segmented into sentences and packed into chunks of whole sentences of at most 256
tokens, with one sentence of overlap between consecutive chunks. Every chunk is embedded with all-MiniLM-L6-v2,
giving 59.4 million chunk vectors. A word level inverted index allows exact whole word retrieval over the full corpus.

### Evidence retrieval

For a keyword, every abstract that contains it as a whole word is retrieved (case insensitive; at most 1,000,000,
sampled with a fixed seed). The chunks of these abstracts are clustered into 50 groups by spherical k-means on cosine
similarity, and the chunk closest to each centroid is taken as a representative. This selects evidence that covers the
distinct senses and contexts in which the keyword occurs, rather than the most frequent one only. When 50 or fewer
abstracts match, each abstract contributes its first chunk that contains the keyword. For each representative, the
sentence containing the keyword and its two neighbouring sentences form the evidence window.

### Grounded definition

Phi-3.5-mini receives only the evidence windows, each tagged with its document id, and is instructed to write a
single sentence definition based on that evidence alone, together with 2 to 5 technical keywords drawn from the
definition and the ids of the supporting documents. The output is validated for structure, for the keyword appearing
as the subject at the start of the sentence, and for at least two usable technical keywords; a failed check triggers a
corrective regeneration. Definitions that still omit the keyword are regenerated with few-shot examples.

### Context tree

The technical keywords of a definition become the node's children, and each child is grounded and defined
independently against the full corpus, so that its meaning is not restricted to the documents of its parent. The tree
is expanded breadth first to depth 3 with at most 5 children per node. Definitions are stored once in a shared word
bank and reused across trees. Trees were built for 3,579 root keywords (diseases and drugs), with 11,728
keywords in the word bank.

### Embeddings

Every definition is encoded by a transformer and summarised under six layer strategies: the word embedding lookup,
the mean of the first two or three layers, and the last layer or the mean of the last two or three layers. Two pooling
schemes are used. In keyword pooling (SapBERT, BERT, BioLORD-2023), the vector is the mean of the tokens of the
keyword's first occurrence in its definition. In mean pooling (BioLORD-2023), it is the mean of all tokens of the
text, as in BioLORD's sentence encoder. BioLORD-2023 is always run with its special tokens, since its upper layers
collapse to nearly identical vectors without them.

The **tree embedding** is the weighted mean of the node vectors, with weight 1 / (depth + 1), so that the root
contributes most. It is computed for the full tree and for the tree cut after depth 2. Three baselines isolate the
contribution of the tree:

- **Baseline 1:** the keyword encoded on its own, with no context.
- **Baseline 2:** the keyword in its own definition, without the tree.
- **Baseline 3:** the mean vector of the keyword over one sentence from each of up to 100,000 abstracts that contain it.

### Medical definitions

Some keywords in the trees are ambiguous and received a non-biomedical definition, which carries that sense into the
tree. Qwen2.5-7B labelled each non-root definition as strictly medical or generic (5,034 and 3,115 of 8,149).
The generic keywords were redefined by Phi-3.5-mini from the same evidence with an instruction to use the biomedical
sense only, and to report when the evidence contains none. 3,058 keywords received a medical definition; 22 had no
medical evidence, and 35 failed the keyword or children checks and kept their original definition. The medical
context trees are rebuilt from these definitions without further generation.

### Definition evaluation

A Qwen2.5-7B judge scores, on a 1 to 5 scale, the relevance of each representative to its keyword, the groundedness
of the definition in the documents it cites, and its groundedness in the entire evidence set.

---

## Outputs

| Path | Contents |
|---|---|
| `word_bank/<keyword>/` | `definition.json` (definition and children), cluster representatives, raw model output, raw vectors |
| `context_trees/<root>/` | `tree.json` and the baseline and tree embeddings of each model |
| `medical_definitions/` | domain labels, regeneration results and summary counts |
| `medical_word_bank/<keyword>/` | medical definition (or the original where none was generated) and its BioLORD vector |
| `medical_context_trees/<root>/` | medical `tree.json` and the mean pooled BioLORD-2023 embeddings |
| `RAG_Eval/` | definition evaluation scores |

Embedding files are named `<baseline1|baseline2|baseline3>_embedding_<model>.json`, `final_embedding_<model>.json`
(full tree) and `final_embedding_level2_<model>.json` (depth 2 tree), where `<model>` is `sapbert`, `bert`, `biolord`
or `biolord_meanpool`. Each holds one 768 dimensional vector per layer strategy.

The corpus databases, chunk embeddings, word index and cluster files are not included in the repository because of
their size.
