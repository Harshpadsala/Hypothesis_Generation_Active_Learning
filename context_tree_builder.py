"""
Context Tree Builder
=====================
Builds a hierarchical context tree for a given keyword using an LLM.

Flow:
    keyword → LLM → definition + sub-keywords → expand → tree → save JSON
"""

import re
import os
import json
import uuid
import torch
from collections import deque
from transformers import AutoTokenizer, AutoModelForCausalLM # type: ignore


def get_device():
    if torch.cuda.is_available(): return "cuda"
    elif torch.backends.mps.is_available(): return "mps" # type: ignore
    return "cpu"

DEVICE = get_device()


class Node:
    """Represents a single node in the context tree."""

    def __init__(self, keyword:str, response:str, parent:object=None, depth:int=1):
        self.keyword = keyword      # the word itself
        self.response = response    # LLM-generated definition
        self.parent = parent        # parent node reference
        self.children = []          # list of child nodes
        self.depth = depth          # depth in the tree (root = 1)

    def add_child(self, child_node):
        child_node.depth = self.depth + 1  # child is one level deeper than parent
        self.children.append(child_node)

    def add_children(self, children_nodes):
        for child_node in children_nodes:
            self.add_child(child_node)

    def is_leaf(self):
        return len(self.children) == 0

    def __repr__(self):
        return f"Node(keyword={self.keyword}), depth={self.depth}\n\nResponse='{self.response}'"


class ContextTree:

    def __init__(self, starting_keyword:str, domain:str,
                 model_to_load:str="microsoft/Phi-3.5-mini-instruct"):
        """Initialize the context tree with an LLM and a starting keyword.

        Args:
            starting_keyword (str): the root keyword to build the tree for
            domain (str): domain context (used for folder organization)
            model_to_load (str): HuggingFace model ID for the LLM
        """
        self.PATH_self_dir = os.path.dirname(os.path.realpath(__file__))
        self.PATH_output_trees = os.path.join(self.PATH_self_dir, 'output_trees')
        self.LOG_dir = os.path.join(self.PATH_output_trees, 'logs')
        self.STARTING_KEYWORD = starting_keyword
        self.DOMAIN = domain

        self.generation_args = {
            "max_new_tokens": 512,
            "temperature": 0.05,   # low temperature = stable, deterministic output
            "do_sample": True      # enables slight variation even at low temperature
        }

        self.load_LLM(model_to_load)
        self.reset_mem()

    def reset_mem(self):
        """Reset logs and prompt to default (no context)."""
        self.LOG_unparsed_response = []   # responses where tech_words could not be parsed
        self.LOG_empty_responses = []     # responses where definition was empty
        self.messages = [
            {"role": "system",
             "content": """You are a GPT that is a topic explorer that defines a given keyword using concise language and lists related sub-keywords in order of relevance.
                            When provided with a keyword and an optional domain, it generates a 1–2 sentence definition incorporating key concepts (sub-keywords) but does not elaborate on them.
                            After the definition, it presents a list called tech_words=[...] containing those sub-keywords, ordered from most to least relevant.
                            The GPT allows users to specify a 'seed' (typically a UUID) to enable deterministic variations of responses for the same keyword.
                            The structure of the response is strict and consistent: definition followed by the tech_words list-"[]", "each element comma separated", with no additional commentary or deviation.
                            Definitions are domain-relevant, informative, and incorporate the listed sub-keywords naturally.
                            Do no explicitly write - '... in the context of X ...'; X being the context.
                            While creating definition of the word, do not paraphrase the keyword, Use the exact same keyword in the definition.
                            The GPT avoids any explanatory commentary or elaboration on the listed sub-keywords, ensuring clarity and adherence to the specified format."""}]

        self.base_prompt = (f"Give a short technical definition of <KEYWORD> in a few lines. "
                            f"If the word has multiple contexts, stick to a single context. "
                            f"While creating definition of the word, do not paraphrase the keyword, Use the exact same keyword in the definition"
                            f"E.g."
                            f"Follow the output format for the technical keywords as mentined before.")

    def reset_mem_ctx(self):
        """Reset logs and prompt with starting keyword as context.
        Used before each new tree generation to avoid context bleeding between runs.
        """
        self.LOG_unparsed_response = []
        self.LOG_empty_responses = []
        self.messages = [
            {"role": "system",
             "content": f"""You are a GPT that is a topic explorer that defines a given keyword using concise language and lists related sub-keywords in order of relevance.
                            When provided with a keyword and a context along with an optional domain, it generates a 1–2 sentence definition incorporating key concepts (sub-keywords) but does not elaborate on them.
                            Your definition should be a natural definition of the keyword IN the given context. do no explicitly write - '... in the context of X ...'; X being the context.
                            After the definition, it presents a list called tech_words=[...] containing those sub-keywords, ordered from most to least relevant.
                            The GPT allows users to specify a 'seed' (typically a UUID) to enable deterministic variations of responses for the same keyword.
                            The structure of the response is strict and consistent: definition followed by the tech_words list-"[]", "each element comma separated", with no additional commentary or deviation.
                            Definitions are domain-relevant, informative, and incorporate the listed sub-keywords naturally.
                            While creating definition of the word, do not paraphrase the keyword, Use the exact same keyword in the definition.
                            The GPT avoids any explanatory commentary or elaboration on the listed sub-keywords, ensuring clarity and adherence to the specified format."""}]

        self.base_prompt = (f"Give a short technical definition of <KEYWORD> in the context of {self.STARTING_KEYWORD} in a few lines. "
                            f"Ensure that the exact form of the <KEYWORD> is used in the definition. Do NOT paraphrase the <KEYWORD>."
                            f"Explicitly just directly define the keyword in the given context. Do not write sentences like - '... in the context of {self.STARTING_KEYWORD}...'"
                            f"Do not use the word {self.STARTING_KEYWORD} unless absolutely necessary."
                            f"While creating definition of the word, do not paraphrase the keyword."
                            f"USE THE EXACT FORM of the <KEYWORD> in the definition."
                            f"DO NOT PARAPHRASE THE <KEYWORD> while creating the definition of it."
                            f"E.g.Follow the output format for the technical keywords as mentioned before.")

    def load_LLM(self, model_to_load, LLM_device_map:str="auto"):
        """Load the LLM tokenizer and model."""
        self.LLM_tokenizer = AutoTokenizer.from_pretrained(model_to_load, trust_remote_code=False, padding_side='left')
        self.LLM_model = AutoModelForCausalLM.from_pretrained(model_to_load, device_map=LLM_device_map, torch_dtype="auto", trust_remote_code=False)

    def _query(self, prompt:str, remember_raw_response:bool=True, no_history:bool=False, use_random_seed:bool=False):
        """Query the LLM with a single prompt.

        Args:
            prompt (str): the prompt to send to the LLM
            remember_raw_response (bool): if False, only stores the definition part in context
            no_history (bool): if True, each query is independent with no conversation history
            use_random_seed (bool): if True, appends a UUID to encourage varied responses

        Returns:
            str: LLM response text
        """
        self.messages.append({"role": "user", "content": prompt})

        # append UUID to prompt to get different outputs for same keyword across runs
        prompt = prompt + '<' + str(uuid.uuid4()) + '>' if use_random_seed else prompt

        if no_history:
            # isolate query — only system prompt + current user message, no prior conversation
            messages = [self.messages[0], {"role": "user", "content": prompt}]
            tokenized_chat = self.LLM_tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        else:
            # include full conversation history for contextual continuity
            tokenized_chat = self.LLM_tokenizer.apply_chat_template(self.messages, add_generation_prompt=True, return_tensors="pt")

        tokenized_chat = tokenized_chat.to(DEVICE)

        output = self.LLM_model.generate(
            input_ids=tokenized_chat["input_ids"],
            attention_mask=tokenized_chat["attention_mask"],
            **self.generation_args
        )

        # decode token IDs back to human-readable text and strip special tokens
        output = self.LLM_tokenizer.batch_decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=True)
        response = output[0].split("<|assistant|>")[-1].split("<|end|>")[0]

        if no_history:
            return response  # no need to update message history

        # store response in conversation history for future context
        if remember_raw_response:
            self.messages.append({"role": "assistant", "content": response})
        else:
            # only store the definition part, not the tech_words list, to keep context clean
            self.messages.append({"role": "assistant", "content": response.split('\n\ntech_words=[')[0]})

        return response

    def _query_batch(self, keywords:list, remember_raw_response:bool=True, no_history:bool=False, use_random_seed:bool=False):
        """Batch query the LLM for multiple keywords at once.
        Processes keywords in sub-batches to avoid GPU OOM errors.

        Args:
            keywords (list): list of keywords to query
            remember_raw_response (bool): if False, only stores the definition part in context
            no_history (bool): if True, each query is independent with no conversation history
            use_random_seed (bool): if True, appends a UUID to encourage varied responses

        Returns:
            list: list of response strings, one per keyword
        """
        batch_msgs = []
        base_prompt = self.base_prompt + '<SEED=' + str(uuid.uuid4()) + '>' if use_random_seed else self.base_prompt

        # build a separate conversation history for each keyword in the batch
        for keyword in keywords:
            if no_history:
                curr_messages_tree = [self.messages[0], {"role": "user", "content": base_prompt.replace("<KEYWORD>", keyword)}]
            else:
                curr_messages_tree = self.messages.copy()
                curr_messages_tree.append({"role": "user", "content": base_prompt.replace("<KEYWORD>", keyword)})
            batch_msgs.append(curr_messages_tree)

        batch_size = 2  # reduce to 1 if OOM errors occur
        all_outputs = []

        # process in sub-batches to avoid loading too much into GPU at once
        for i in range(0, len(batch_msgs), batch_size):
            sub_batch_msgs = batch_msgs[i:i+batch_size]
            sub_tokenized = self.LLM_tokenizer.apply_chat_template(
                sub_batch_msgs,
                add_generation_prompt=True,
                return_tensors="pt",
                padding=True
            ).to(DEVICE)

            with torch.no_grad():  # disable gradient tracking for faster inference
                sub_output = self.LLM_model.generate(**sub_tokenized, **self.generation_args)

            decoded = self.LLM_tokenizer.batch_decode(sub_output, skip_special_tokens=False, clean_up_tokenization_spaces=True)
            all_outputs.extend(decoded)
            torch.cuda.empty_cache()  # free GPU memory after each sub-batch

        # extract clean responses and update conversation history in order
        batch_responses = []
        for i, keyword in enumerate(keywords):
            response = all_outputs[i].split("<|assistant|>")[-1].split("<|end|>")[0]
            batch_responses.append(response)

            if not no_history:
                self.messages.append({"role": "user", "content": self.base_prompt.replace("<KEYWORD>", keyword)})
                if remember_raw_response:
                    self.messages.append({"role": "assistant", "content": response})
                else:
                    self.messages.append({"role": "assistant", "content": response.split('\n\ntech_words=[')[0]})

        return batch_responses

    def extract_info(self, response, keyword):
        """Extract sub-keywords from raw LLM response using regex.

        Args:
            response (str): raw LLM response
            keyword (str): the keyword being defined (excluded from sub-keywords)

        Returns:
            list: filtered list of sub-keywords
        """
        # try strict match first (tech_words=[...]), fall back to looser pattern if needed
        words_match = re.search(r"(?i)tech_words=\[(.*?)\]", response)
        if not words_match:
            words_match = re.search(r"tech_words=\[*(.*)\]*[^\]|$]", response)

        words = words_match.group(1).split(', ') if words_match else []

        filtered_keywords = []
        for word in words:
            word = word.strip().strip('"')
            # skip duplicates, single characters, and the keyword itself
            if word not in filtered_keywords and len(word) > 1 and word.lower() != keyword.lower():
                filtered_keywords.append(word)

        return filtered_keywords

    def bfs(self, starting_keyword:str, depth_cap:int=4, use_random_seed:bool=False,
            remember_raw_response:bool=True, batch_query:bool=False, no_history:bool=False):
        """Build the context tree using BFS expansion from the starting keyword.

        Args:
            starting_keyword (str): root keyword to start expansion from
            depth_cap (int): maximum depth of the tree
            use_random_seed (bool): append UUID to prompts for varied responses
            remember_raw_response (bool): whether to keep full LLM response in context
            batch_query (bool): send multiple keyword queries in one batch
            no_history (bool): each query is independent with no conversation history

        Returns:
            Node: root node of the fully expanded context tree
        """
        NODE_root = Node(keyword=starting_keyword, response=None)  # type: ignore

        queue = deque([NODE_root])
        while queue:
            node = queue.popleft()

            # stop expanding if we've reached the depth limit
            if node.depth > depth_cap:
                continue

            # query LLM for the root node's definition if not already set
            if node.response is None:
                node.response = self._query(
                    self.base_prompt.replace("<KEYWORD>", starting_keyword),
                    remember_raw_response,
                    use_random_seed=use_random_seed
                )

            # extract child keywords from the LLM response
            new_keywords = self.extract_info(node.response, node.keyword)

            # log failures for debugging
            if node.response.split('tech_words')[0] == ' ':
                self.LOG_empty_responses.append(node.response)
            if len(new_keywords) == 0:
                self.LOG_unparsed_response.append(node.response)

            # query all child keywords in one batch for speed
            if batch_query and len(new_keywords) > 0:
                batch_responses = self._query_batch(new_keywords, remember_raw_response, no_history, use_random_seed=use_random_seed)

            for i, keyword in enumerate(new_keywords):
                if keyword.lower() == node.keyword.lower():
                    continue  # avoid self-referential loops

                if batch_query:
                    child_response = batch_responses[i]  # type: ignore
                else:
                    child_response = self._query(
                        self.base_prompt.replace("<KEYWORD>", keyword),
                        remember_raw_response,
                        use_random_seed=use_random_seed
                    )

                child_node = Node(keyword=keyword, response=child_response, depth=node.depth + 1, parent=node)
                node.add_child(child_node)
                queue.append(child_node)  # add to queue for further expansion

        return NODE_root

    def save_tree(self, starting_keyword:str, root_node:Node):
        """Save tree.json, lookup_table.json, conversation.json, and LOG_failed_responses.json
        directly in the keyword folder (no run subfolders).

        Args:
            starting_keyword (str): the root keyword
            root_node (Node): the root node of the built context tree
        """
        tree_dictionary = {}
        lookup_dictionary = {}

        def build_tree_recursive(node):
            # lookup table maps each keyword to its depth, parent, and full node content
            lookup_dictionary[node.keyword] = {
                "content": str(node),
                "depth": node.depth,
                "parent": node.parent.keyword if node.parent else None
            }
            child_dict = {}
            for child in node.children:
                # strip tech_words from response — only keep the clean definition
                child_dict[child.keyword] = {
                    "depth": child.depth,
                    "response": child.response.split('tech_words')[0],
                    "children": build_tree_recursive(child)
                }
            return child_dict

        tree_dictionary[root_node.keyword] = {
            "depth": root_node.depth,
            "response": root_node.response.split('tech_words')[0],
            "children": build_tree_recursive(root_node)
        }

        output_dir = os.path.join(self.PATH_output_trees, self.DOMAIN, starting_keyword)
        log_file = os.path.join(output_dir, 'LOG_failed_responses.json')
        os.makedirs(output_dir, exist_ok=True)

        with open(f"{output_dir}/tree.json", "w") as f:
            json.dump(tree_dictionary, f, indent=4)

        with open(f"{output_dir}/lookup_table.json", "w") as f:
            json.dump(lookup_dictionary, f, indent=4)

        with open(f"{output_dir}/conversation.json", "w") as f:
            json.dump({'conversation': self.messages}, f, indent=4)

        # append to existing log file if it exists, otherwise create new
        if os.path.isfile(log_file):
            with open(log_file, 'r') as f:
                log_info = json.load(f)
            log_info.update({
                "unparsed_responses": self.LOG_unparsed_response,
                "empty_responses": self.LOG_empty_responses
            })
        else:
            log_info = {
                "unparsed_responses": self.LOG_unparsed_response,
                "empty_responses": self.LOG_empty_responses
            }
        with open(log_file, 'w') as f:
            json.dump(log_info, f)


if __name__ == "__main__":
    keyword = "actor"
    domain = "male - female"

    OBJ_context_tree = ContextTree(starting_keyword=keyword, domain=domain)
    NODE_root = OBJ_context_tree.bfs(keyword, depth_cap=2, batch_query=True, no_history=True)
    OBJ_context_tree.save_tree(keyword, NODE_root)
