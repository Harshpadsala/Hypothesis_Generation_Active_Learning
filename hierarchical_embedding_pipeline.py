"""
Hierarchical Embedding Pipeline
=================================
Orchestrates the full pipeline for one keyword:
    1. Build context tree using LLM
    2. Generate BERT embeddings for all 6 layer strategies
    3. Compute depth-weighted final embeddings
    4. Save all outputs in the keyword's folder
"""

import os
import time
import json
import numpy as np
import torch
from datetime import datetime

import context_tree_builder as ctb
import hierarchical_emb_tree_builder as heb


class HierarchicalEmbPipeline:

    def __init__(self, keyword:str, domain:str,
                 MODEL_gen_llm:str='microsoft/Phi-3.5-mini-instruct',
                 MODEL_emb:str='',
                 BATCH_QUERY:bool=False):
        """Full pipeline that builds a context tree for a keyword and generates
        hierarchical BERT embeddings for all nodes in that tree.

        Args:
            keyword (str): the keyword to build the tree for
            domain (str): domain the keyword belongs to (used for folder organization)
            MODEL_gen_llm (str): LLM used for context tree generation
            MODEL_emb (str): BERT model used for embedding generation
            BATCH_QUERY (bool): enable batch querying for faster LLM processing
        """
        self.PATH_self_dir = os.path.dirname(os.path.realpath(__file__))
        self.MODEL_emb = MODEL_emb

        # Initialize context tree builder (LLM side)
        self.OBJContextTree = ctb.ContextTree(
            starting_keyword=keyword,
            domain=domain,
            model_to_load=MODEL_gen_llm
        )
        self.OBJContextTree.reset_mem_ctx()

        # LLM generation arguments
        self.MODEL_ARGS_gen_llm = {
            "remember_raw_response": False,
            "batch_query": BATCH_QUERY,
            "no_history": False,
            "use_random_seed": False
        }

        # Initialize embedding builder (BERT side)
        self.OBJHierarchEmb = heb.HierarchEmbdTree()

    def create_embedding(self, depth_cap:int=2):
        """Run the full pipeline for one keyword.

        Steps:
            1. Build context tree using LLM
            2. Save tree.json directly in keyword folder (no run_1 subfolder)
            3. Generate BERT embeddings for all 6 layer strategies
            4. Compute final depth-weighted embeddings
            5. Save all outputs next to tree.json

        Args:
            depth_cap (int): maximum depth of the context tree

        Returns:
            tuple: (context_tree_time, embedding_time, num_nodes)
        """
        # ── Step 1: Build and save context tree ──────────────────────────────
        TIME_context_tree_start = time.time()

        NODE_root = self.OBJContextTree.bfs(
            self.OBJContextTree.STARTING_KEYWORD,
            depth_cap=depth_cap,
            **self.MODEL_ARGS_gen_llm
        )
        print(f"Tree.json created at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


        # run_n=None ensures tree.json is saved directly in keyword folder, no run_1 subfolder
        self.OBJContextTree.save_tree(
            self.OBJContextTree.STARTING_KEYWORD,
            NODE_root,
        )
        torch.cuda.empty_cache()
        self.OBJContextTree.reset_mem_ctx()

        TIME_context_tree_total = time.time() - TIME_context_tree_start
        print(f"Tree.json saved at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        del self.OBJContextTree.LLM_model
        torch.cuda.empty_cache()
        # then load BERT


        # ── Step 2: Generate BERT embeddings for all 6 layer strategies ───────
        TIME_embedding_start = time.time()

        PATH_domain_folder = os.path.join(
            self.OBJContextTree.PATH_output_trees,
            self.OBJContextTree.DOMAIN             # ← domain folder, correct level
        )

        PATH_keyword_folder = os.path.join(
            PATH_domain_folder,
            self.OBJContextTree.STARTING_KEYWORD   # ← still needed for step 3
        )

        node_per_keyword = self.OBJHierarchEmb.create_embeddings(
            PATH_ContextForst=PATH_domain_folder,
            layer_strategy='all',
            topic=self.OBJContextTree.STARTING_KEYWORD,
            keyword_filter=self.OBJContextTree.STARTING_KEYWORD  # ← only process current keyword
        )

        torch.cuda.empty_cache()

        # ── Step 3: Compute and save final weighted embeddings ────────────────
        self._compute_final_embeddings(PATH_keyword_folder)

        TIME_embedding_total = time.time() - TIME_embedding_start

        return TIME_context_tree_total, TIME_embedding_total, node_per_keyword

    def _compute_final_embeddings(self, PATH_keyword_folder:str):
        """Compute depth-weighted final embeddings from the 6 layer embedding files.
        Saves final_embedding.json next to tree.json in the keyword folder.

        Weighting formula:
            weight = 1 / (depth + 1) per node
            Each occurrence vector within a node is weighted independently — no mean-pooling.
            final = sum(weight * occurrence_vector) / sum(weight)

        Args:
            PATH_keyword_folder (str): path to keyword folder containing
                                       tree.json and 6 embdng_tree_v2_*.json files
        """
        LAYER_NAMES = ["first", "first_two", "first_three", "last", "last_two", "last_three"]
        keyword = self.OBJContextTree.STARTING_KEYWORD
        keyword_result = {}

        for layer in LAYER_NAMES:
            layer_file = os.path.join(PATH_keyword_folder, f"embdng_tree_v2_{layer}.json")
            if not os.path.exists(layer_file):
                print(f"  [SKIP] {keyword} / {layer} - embedding file not found")
                continue

            with open(layer_file, "r") as f:
                layer_data = json.load(f)

            weighted_sum = None
            weight_total = 0.0

            for node_key, node in layer_data.items():
                depth = node["data"][0]
                weight = 1.0 / (depth + 1)

                for occurrence_vec in node["raw_enc"]:
                    vec = np.array(occurrence_vec)
                    weighted_sum = weight * vec if weighted_sum is None else weighted_sum + weight * vec
                    weight_total += weight

            if weighted_sum is not None and weight_total > 0:
                keyword_result[layer] = (weighted_sum / weight_total).tolist()
            else:
                print(f"  [EMPTY] {keyword} / {layer} - no valid vectors found")

        out_file = os.path.join(PATH_keyword_folder, "final_embedding.json")
        with open(out_file, "w") as f:
            json.dump({keyword: keyword_result}, f)
        print(f"  [SAVED] final_embedding.json for {keyword}")