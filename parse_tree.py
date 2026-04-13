# this file is Tree engine + Tree Validator  
# Does two things - parse tree and find all the occurance of perticular keyword and also find problematic node in the trees.

import json
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from collections import deque

'''
JSON file
    ↓
parse_tree_json()
    ↓
TreeNode objects (tree structure)
    ↓
iter_nodes()  → traversal
    ↓
build_keyword_index() → fast lookup
    ↓
query_with_index() → search
    ↓
find_problematic_nodes() → validation
    ↓
pretty_print_nodes() / pretty_print_problematic_nodes()
    ↓
print_tree_quality()
'''


# creating perticular node for search
@dataclass
class TreeNode:
    keyword: str
    depth: int
    response: str
    parent: Optional["TreeNode"] = field(default=None, repr=False)
    children: List["TreeNode"] = field(default_factory=list)

    @property
    def clean_response(self) -> str:
        text = self.response.strip()
        text = re.sub(r"(?i)^definition:\s*", "", text)
        return text

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __repr__(self):
        return f"TreeNode(keyword={self.keyword!r}, depth={self.depth}, children={len(self.children)})"



# Actual Json Tree Parser 
def _parse_node(keyword: str, node_dict: dict, parent: Optional[TreeNode] = None) -> TreeNode:
    '''
        Creates a TreeNode
        Reads children from JSON
        Recursively parses children
        Links parent ↔ child
        Returns node
    '''
    node = TreeNode(
        keyword=keyword,
        depth=node_dict["depth"],
        response=node_dict.get("response", ""),
        parent=parent,
    )

    # creates proper tree and returns root node

    for child_kw, child_dict in node_dict.get("children", {}).items():
        child = _parse_node(child_kw, child_dict, parent=node)
        node.children.append(child)

    return node


def parse_tree_json(path: str) -> TreeNode:
    '''
        Opens JSON file
        Loads JSON
        Gets root node
        Calls recursive parser
        Returns root TreeNode
    '''
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if len(data) != 1:
        raise ValueError(f"Expected exactly 1 root key in {path}")

    root_keyword, root_dict = next(iter(data.items()))
    return _parse_node(root_keyword, root_dict)



# BFS traversal 
def iter_nodes(root: TreeNode):
    """Breadth-first traversal of the tree and returning each nodes of the tree individually """
    queue = deque([root]) 
    while queue:
        node = queue.popleft()
        yield node
        queue.extend(node.children)



# path from root to node
def get_path_to_root(node: TreeNode) -> List[str]:
    '''
        classic way to find path of the node in the tree
    '''
    path = []
    current = node
    while current is not None:
        path.append(current.keyword)
        current = current.parent

    return list(reversed(path)) # returns list of nodes from root to node individually 

# search node - Query hit 
def find_nodes_info(root: TreeNode, keyword: str):
    '''
        For each matching node it returns:
            node_name
            parent_name
            children
            depth
            path
            response
    '''
    keyword_lower = keyword.lower()
    results = []

    for node in iter_nodes(root): # calling iter_nodes function to get all the nodes individually 
        if node.keyword.lower() == keyword_lower: # if node is found -> create perticular structure to present node
            results.append({
                "node_name": node.keyword,
                "parent_name": node.parent.keyword if node.parent else None,
                "children": [child.keyword for child in node.children],
                "depth": node.depth,
                "path": " > ".join(get_path_to_root(node)),
                "response": node.clean_response
            })

    return results

# Index - Fast Lookups 
def build_keyword_index(root: TreeNode) -> Dict[str, List[TreeNode]]:
    '''
        Builds dictionary - to reduce searching time from O(N) to O(1)
        {
            "governance": [node1, node2],
            "rules": [node3],
            "policy": [node4]
        }
    '''
    index_dictionary  = {}
    for node in iter_nodes(root): # calls iter_nodes to parse Tree of objects 
        key = node.keyword.lower() # finds the key of the node 
        index_dictionary.setdefault(key, []).append(node) # if index is already in dict then use it else create new index with empty list and append current node in it 

    # print("*************************************************")
    # print("printing index index_dictionary")
    # for i in index_dictionary:
    #     print(i,index_dictionary[i])
    # print("*************************************************")
    return index_dictionary # returns dictionary



def query_with_index(index, keyword: str):
    '''
        uses index to find the node in dictionary
        here index is a dictionary , keyword is word itself which we are trying to find in json tree
    '''
    nodes = index.get(keyword.lower(), [])
    results = []

    for node in nodes:
        results.append({
            "node_name": node.keyword,
            "parent_name": node.parent.keyword if node.parent else None,
            "children": [child.keyword for child in node.children],
            "depth": node.depth,
            "path": " > ".join(get_path_to_root(node)),
            "response": node.clean_response
        })

    return results



# pretty printing for our need 
def pretty_print_nodes(results):
    if not results:
        print("No nodes found")
        return

    for i, r in enumerate(results, 1):
        print(f"\nMatch {i}")
        print("-" * 50)
        print(f"Node     : {r['node_name']}")
        print(f"Parent   : {r['parent_name']}")
        print(f"Depth    : {r['depth']}")
        print(f"Path     : {r['path']}")
        print(f"Children : {', '.join(r['children']) if r['children'] else 'None'}")
        print(f"Response : {r['response']}")

# find problematic nodes 
# keyword must appear EXACTLY in response (case insensitive)
def find_problematic_nodes(root: TreeNode):
    """
    Find nodes where keyword does NOT appear in response.
    Also include full structural info for debugging.
    """
    problematic = []

    for node in iter_nodes(root):
        keyword = node.keyword.strip().lower()
        response = node.clean_response.lower()

        pattern = rf'\b{re.escape(keyword)}\b'

        if not re.search(pattern, response):
            problematic.append({
                "node_name": node.keyword,
                "parent_name": node.parent.keyword if node.parent else None,
                "children": [child.keyword for child in node.children],
                "depth": node.depth,
                "path": " > ".join(get_path_to_root(node)),
                "response": node.clean_response
            })

    return problematic



# pretty print problematic nodes
def pretty_print_problematic_nodes(problematic_nodes):
    if not problematic_nodes:
        print("\nNo problematic nodes found")
        return

    print("\nProblematic Nodes")
    print("=" * 60)

    for i, node in enumerate(problematic_nodes, 1):
        print(f"\nIssue {i}")
        print("-" * 50)
        print(f"Node     : {node['node_name']}")
        print(f"Depth    : {node['depth']}")
        print(f"Path     : {node['path']}")
        print(f"Response : {node['response']}")



# Tree quality report
def print_tree_quality(root: TreeNode, problematic_nodes):
    total_nodes = sum(1 for _ in iter_nodes(root))
    bad_nodes = len(problematic_nodes)
    good_nodes = total_nodes - bad_nodes
    quality_score = good_nodes / total_nodes if total_nodes > 0 else 1

    print("\nTree Quality Report")
    print("=" * 60)
    print(f"Total Nodes       : {total_nodes}")
    print(f"Valid Nodes       : {good_nodes}")
    print(f"Problematic Nodes : {bad_nodes}")
    print(f"Quality Score     : {quality_score:.2f}")



# load tree 
def load_tree(file_path: str) -> TreeNode:
    return parse_tree_json(file_path)



# find desired keyword in the tree
def query_tree(file_path: str, keyword: str) -> List[Dict]:
    root = parse_tree_json(file_path)
    return find_nodes_info(root, keyword)



# test the tree parser 
root = load_tree("./json_trees_for_testing/tree_council.json")

# keyword search
index = build_keyword_index(root)
results = query_with_index(index, "explain")
pretty_print_nodes(results)

# problematic nodes
problem_nodes = find_problematic_nodes(root)
pretty_print_problematic_nodes(problem_nodes)

# tree quality
print_tree_quality(root, problem_nodes)