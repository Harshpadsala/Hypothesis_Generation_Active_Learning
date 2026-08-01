import os
import json
from tqdm import tqdm # type: ignore
import numpy as np # type: ignore
import torch

from transformers import AutoTokenizer, AutoModel # type: ignore

class HierarchEmbdTree:
    def __init__(self, model_control:str='bert-base-uncased', device:str='cuda'):
        """This class is used to created embedding tree from context trees

        Args:
            model_control (str, optional): the model of choice. Defaults to 'bert-base-uncased'.
            device (str, optional): The device to use. Defaults to 'cuda'.
        """
        self.device = device
        self.PATH_self_dir = os.path.dirname(os.path.realpath(__file__))
        self.MODEL_control = AutoModel.from_pretrained(model_control, output_hidden_states=True).to(self.device)
        self.TOKENIZER_control = AutoTokenizer.from_pretrained(model_control) # converts text into token ids

    def load_json_tree(self, PATH_tree:str):
        """Function to load the json tree

        Args:
            PATH_tree (str): Path to the tree that needs to be loaded

        Returns:
            dict: dictionary object of the context tree loaded from the json file
        """
        with open(PATH_tree, 'r') as f:
            json_tree = json.load(f) # reads json file into python dictionary
        return json_tree
    
    def embed_texts(self, texts, layer_strategy:str='last_two'):
        """A method to get batch of embeddings for given batch of texts.

        Args:
            texts (list): list of sentences to get the embedding for
            layer_strategy (str): which BERT layer(s) to use. Options:
                'first'       - raw word embeddings 
                'first_two'   - average of raw word embeddings + output of transformer block 1
                'first_three' - average of raw word embeddings + output of transformer block 1 + output of transformer block 2
                'last'        - final transformer layer
                'last_two'    - average of last 2 layers
                'last_three'  - average of last 3 layers
                'all'         - all 6 strategies in one pass (returns dict)

        Returns:
            tuple: (embeddings, input_ids, offsets)
                for 'all': embeddings is dict { strategy: list of numpy arrays per text }
                for others: embeddings is a tensor
        """
        encoding = self.TOKENIZER_control(
            texts,
            max_length=512,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {k: encoding[k].to(self.device) for k in ["input_ids", "token_type_ids", "attention_mask"] if k in encoding}
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].unsqueeze(-1)  # (batch, seq, 1) for broadcasting

        if layer_strategy == 'static':
            # Raw word embedding lookup — no transformer blocks, no context
            # masked_fill zeros out padding token positions so they don't pollute keyword extraction
            with torch.no_grad():
                embeddings = self.MODEL_control.embeddings.word_embeddings(input_ids)
            embeddings = embeddings.masked_fill(attention_mask.logical_not(), 0)

        elif layer_strategy == 'all':
            # Run BERT once and compute all 6 strategies in one forward pass
            with torch.no_grad():
                outputs = self.MODEL_control(**inputs)
                hidden_states = outputs.hidden_states  # tuple of 13 tensors

                # 'first' uses raw word embeddings (static, no transformer context)
                first_emb = self.MODEL_control.embeddings.word_embeddings(input_ids).masked_fill(attention_mask.logical_not(), 0)

            emb_dict = {
                'first':       first_emb,
                # mean of raw word embeddings + output of transformer block 1
                'first_two':   torch.mean(torch.stack([first_emb, hidden_states[1]]), dim=0).masked_fill(attention_mask.logical_not(), 0),
                # mean of raw word embeddings + output of transformer block 1 + output of transformer block 2
                'first_three': torch.mean(torch.stack([first_emb, hidden_states[1], hidden_states[2]]), dim=0).masked_fill(attention_mask.logical_not(), 0),
                'last':        hidden_states[-1].masked_fill(attention_mask.logical_not(), 0),
                'last_two':    torch.mean(torch.stack(hidden_states[-2:]), dim=0).masked_fill(attention_mask.logical_not(), 0),
                'last_three':  torch.mean(torch.stack(hidden_states[-3:]), dim=0).masked_fill(attention_mask.logical_not(), 0),
            }

            # Convert each strategy tensor to list of numpy arrays (one per text in batch)
            embeddings = {}
            for k, v in emb_dict.items():
                embeddings[k] = []
                for emb in v:
                    embeddings[k].append(emb.cpu().numpy())

        else:
            # Single strategy path
            with torch.no_grad():
                outputs = self.MODEL_control(**inputs)
            hidden_states = outputs.hidden_states

            if layer_strategy == 'first':
                # Raw word embeddings — no transformer context
                embeddings = self.MODEL_control.embeddings.word_embeddings(input_ids)
            elif layer_strategy == 'first_two':
                # mean of raw word embeddings + output of transformer block 1
                first_emb = self.MODEL_control.embeddings.word_embeddings(input_ids)
                embeddings = torch.mean(torch.stack([first_emb, hidden_states[1]]), dim=0)
            elif layer_strategy == 'first_three':
                # mean of raw word embeddings + output of transformer block 1 + output of transformer block 2
                first_emb = self.MODEL_control.embeddings.word_embeddings(input_ids)
                embeddings = torch.mean(torch.stack([first_emb, hidden_states[1], hidden_states[2]]), dim=0)
            elif layer_strategy == 'last':
                embeddings = hidden_states[-1]
            elif layer_strategy == 'last_two':
                embeddings = torch.mean(torch.stack(hidden_states[-2:]), dim=0)
            elif layer_strategy == 'last_three':
                embeddings = torch.mean(torch.stack(hidden_states[-3:]), dim=0)
            else:
                raise ValueError("Invalid layer_strategy: choose from ['static', 'first', 'first_two', 'first_three', 'last', 'last_two', 'last_three', 'all']")

            # Zero out padding token positions
            embeddings = embeddings.masked_fill(attention_mask.logical_not(), 0)

        return embeddings, encoding["input_ids"], encoding["offset_mapping"]


    def tokenize_and_find(self, texts, keywords):
        """Find token-level positions of keywords inside texts.

        Supports multiple keywords (list) or single keyword (string).
        Returns list of [text_idx, [token_position_tuples]]
        """
        if isinstance(keywords, str):
            keywords = [keywords]

        # Convert each keyword to its BERT sub-word token IDs
        keyword_id_groups = []
        for kw in keywords:
            tokens = self.TOKENIZER_control.tokenize(kw)
            ids = self.TOKENIZER_control.convert_tokens_to_ids(tokens)
            keyword_id_groups.append(ids)

        inputs = self.TOKENIZER_control(
            texts,
            max_length=512,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        results = []
        for i in range(len(texts)):
            token_ids = inputs['input_ids'][i].tolist()
            match_positions = []

            # Sliding window scan for each keyword's token ID sequence
            for keyword_ids in keyword_id_groups:
                for j in range(len(token_ids) - len(keyword_ids) + 1):
                    if token_ids[j:j + len(keyword_ids)] == keyword_ids:
                        match_positions.append(tuple(range(j, j + len(keyword_ids))))

            if match_positions:
                results.append([i, match_positions])

        return results

    def fetch_embedding(self, keyword:str, response:str=None, layer_strategy:str='last_three'): # type: ignore
        """Get embeddings for a keyword within its response text.

        If LLM response is empty, response falls back to keyword itself.
        Since BERT is deterministic, keyword alone still gives a valid constant embedding —
        this ensures we never lose a node just because the LLM failed to define it.

        Args:
            keyword (str): the keyword to extract embedding for
            response (str): the LLM-generated definition text containing the keyword
            layer_strategy (str): which layer(s) to use

        Returns:
            For 'all': dict { strategy_name: np.array(num_matches, 768) }
            For others: np.array(num_matches, 768)
        """
        # Run BERT on the response text to get embeddings for all requested layers
        embedding, _, _ = self.embed_texts([response], layer_strategy=layer_strategy)

        if layer_strategy == 'all':
            all_embeddings = {}

            for strategy, emb in embedding.items(): # type: ignore
                # Find where the keyword appears in the response at token level
                keyword_matches = self.tokenize_and_find([response], keyword)

                embs_batch = []
                occurrence_idx = 0  # tracks which match in keyword_matches we're currently processing

                # emb is a list of numpy arrays (one per text in batch)
                # convert back to tensor for positional indexing: emb[text_idx, token_idx, hidden_dim]
                emb_tensor = torch.tensor(np.array(emb))

                for i in range(len(emb_tensor)):  # iterate over each text in the batch
                    embs_t = []
                    if occurrence_idx < len(keyword_matches):
                        match_idx = keyword_matches[occurrence_idx][0]  # which text this match belongs to
                        if match_idx == i:
                            # keyword found in this text — extract and mean-pool its sub-word token embeddings
                            for token_group in keyword_matches[occurrence_idx][1]:
                                embs_t.append(emb_tensor[i, list(token_group), :].mean(dim=0).cpu().tolist())
                            occurrence_idx += 1  # move to next match
                        else:
                            embs_t = []  # keyword not in this text
                    embs_batch.append(embs_t)

                # embs_batch[0] because we always pass single text [response]
                emd = np.array(embs_batch[0])
                all_embeddings[strategy] = emd
            return all_embeddings

        else:
            # Single strategy path — same logic as 'all' but for one layer tensor
            keyword_matches = self.tokenize_and_find([response], keyword)
            embs_batch = []
            occurrence_idx = 0  # tracks which match in keyword_matches we're currently processing

            for i in range(len(embedding)):  # iterate over each text in the batch
                embs_t = []
                if occurrence_idx < len(keyword_matches):
                    match_idx = keyword_matches[occurrence_idx][0]  # which text this match belongs to
                    if match_idx == i:
                        # keyword found in this text — extract and mean-pool its sub-word token embeddings
                        for token_group in keyword_matches[occurrence_idx][1]:
                            embs_t.append(embedding[i, list(token_group), :].mean(dim=0).cpu().tolist()) # type: ignore
                        occurrence_idx += 1  # move to next match
                    else:
                        embs_t = []  # keyword not in this text
                embs_batch.append(embs_t)

            # embs_batch[0] because we always pass single text [response]
            emd = np.array(embs_batch[0])
            return emd

    def process_tree(self, tree_dict:dict, layer_strategy:str='last_three'):
        """Recursively walk the tree and collect embeddings for all nodes.

        KEY CHANGE from old approach:
            Old: key = keyword          → duplicate keywords overwrote each other
            New: key = keyword||parent  → every node stored independently

        data field:
            Old: [depth, freq, response]  → freq and w88_enc removed
            New: [depth, response]

        Args:
            tree_dict (dict): the loaded tree.json dictionary
            layer_strategy (str): which layer(s) to use

        Returns:
            For 'all': (strategy_dicts, num_nodes)
                       strategy_dicts = { strategy: { 'keyword||parent': { data, raw_enc } } }
            For others: (embedding_coeff, num_nodes)
                        embedding_coeff = { 'keyword||parent': { data, raw_enc } }
        """
        num_nodes = 0

        if layer_strategy == 'all':
            strategy_dicts = {}  # { strategy_name: { node_key: { data, raw_enc } } }

            def process_nodes_all(tree_dict:dict, parent=None):
                nonlocal num_nodes
                for keyword, node_dict in tree_dict.items():
                    if node_dict.get("response"):
                        num_nodes += 1

                    # NEW: unique key per node using keyword and its parent
                    node_key = f"{keyword}||{parent}"

                    embdg_dict = self.fetch_embedding(keyword, node_dict["response"], layer_strategy=layer_strategy)
                    if embdg_dict:
                        for strategy, embdg in embdg_dict.items(): # type: ignore
                            if strategy not in strategy_dicts:
                                strategy_dicts[strategy] = {}
                            strat_dict = strategy_dicts[strategy]
                            if len(embdg) > 0:
                                # Store node independently — no freq merging, no w88_enc
                                strat_dict[node_key] = {
                                    "data": [node_dict['depth'], node_dict['response']],  # [depth, response]
                                    "raw_enc": embdg.tolist()
                                }

                    # Recurse into children, passing current keyword as parent
                    if len(node_dict['children']) != 0:
                        process_nodes_all(node_dict["children"], parent=keyword)

            process_nodes_all(tree_dict=tree_dict)
            return strategy_dicts, num_nodes

        else:
            embedding_coeff = {}  # { 'keyword||parent': { data, raw_enc } }

            def process_nodes(tree_dict:dict, parent=None):
                nonlocal num_nodes
                for keyword, node_dict in tree_dict.items():
                    if node_dict.get("response"):
                        num_nodes += 1

                    # NEW: unique key per node using keyword and its parent
                    node_key = f"{keyword}||{parent}"

                    embdg = self.fetch_embedding(keyword, node_dict["response"], layer_strategy=layer_strategy)
                    if len(embdg) > 0:
                        # Store node independently — no freq merging, no w88_enc
                        embedding_coeff[node_key] = {
                            "data": [node_dict['depth'], node_dict['response']],  # [depth, response]
                            "raw_enc": embdg.tolist() # type: ignore
                        }

                    # Recurse into children, passing current keyword as parent
                    if len(node_dict['children']) != 0:
                        process_nodes(node_dict["children"], parent=keyword)

            process_nodes(tree_dict=tree_dict)
            return embedding_coeff, num_nodes
    def create_embeddings(self, PATH_ContextForst:str, layer_strategy:str='all', topic:str='None', keyword_filter:str=None):

        """Walk keyword folders in PATH_ContextForst, generate embeddings and save next to tree.json.

        Folder structure expected:
            PATH_ContextForst/
                keyword_folder/
                    tree.json
                    embdng_tree_v2_*.json  (generated here)

        Args:
            PATH_ContextForst (str): path to the domain folder containing keyword subfolders
            layer_strategy (str): which layer(s) to use
            topic (str): used for tqdm label only
            keyword_filter (str): if provided, only process this specific keyword folder

        Returns:
            list: num_nodes per keyword (used for time analysis plot in MAIN pipeline)
        """
        node_per_keyword = []

        for keyword_folder in tqdm(os.listdir(PATH_ContextForst), desc=f"Calc Embd for - {topic}"):

            # Skip non-keyword files
            if keyword_folder == 'LOG_failed_responses.json':
                continue

            # If a specific keyword is requested, skip all others
            if keyword_filter and keyword_folder != keyword_filter:
                continue

            PATH_tree = os.path.join(PATH_ContextForst, keyword_folder, 'tree.json')
            if not os.path.isfile(PATH_tree):
                print(f"[SKIP] tree.json not found: {PATH_tree}")
                continue

            json_tree = self.load_json_tree(PATH_tree)
            embedding_coeff, num_nodes = self.process_tree(json_tree, layer_strategy=layer_strategy)

            if layer_strategy == 'all':
                # Save one JSON file per strategy next to tree.json
                for strategy, strat_dict in embedding_coeff.items():
                    PATH_out_embd_tree = os.path.join(PATH_ContextForst, keyword_folder, f"embdng_tree_v2_{strategy}.json")
                    with open(PATH_out_embd_tree, 'w') as f:
                        json.dump(strat_dict, f)
            else:
                # Single strategy — save one file
                PATH_out_embd_tree = os.path.join(PATH_ContextForst, keyword_folder, 'embdng_tree_v2.json')
                with open(PATH_out_embd_tree, 'w') as f:
                    json.dump(embedding_coeff, f)

            node_per_keyword.append(num_nodes)

        return node_per_keyword

if __name__ == '__main__':
    domain = "test1 - test2"

    PATH_self_dir = os.path.dirname(os.path.realpath(__file__))
    PATH_domain = os.path.join(PATH_self_dir, "output_trees", domain)

    topics = ['time', 'machine']

    OBJ_EmbTree = HierarchEmbdTree()  # load model once, reuse for all topics
    for topic in topics:
        OBJ_EmbTree.create_embeddings(
            PATH_domain,
            layer_strategy='all',
            topic=topic,
            keyword_filter=topic  # only process this specific keyword
        )