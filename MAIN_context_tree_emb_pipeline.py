"""
MAIN - Hierarchical Context Tree Embedding Pipeline
=====================================================
Entry point for the full pipeline. For each keyword:
    1. Builds a context tree using an LLM
    2. Generates BERT embeddings for all 6 layer strategies
    3. Computes final depth-weighted embeddings
    4. Logs timing and plots performance

Usage:
    python MAIN_context_tree_emb_pipeline.py
"""

import os
import time
import pandas as pd
import plotly.express as px
from datetime import datetime

from hierarchical_embedding_pipeline import HierarchicalEmbPipeline


def plot_time_analysis(TIME_context_tree, TIME_embedding_tree, TIME_total:float, PATH_output_dir:str, node_per_keyword:list):
    """Plot context tree and embedding times as an interactive Plotly line chart.
    Saved as HTML file in the output directory.
    """
    df = pd.DataFrame({
        'Keyword Index': range(len(TIME_context_tree)),
        'Context Tree Creation Time': TIME_context_tree,
        'Hierarchical Embedding Time': TIME_embedding_tree,
        'LLM Calls': node_per_keyword
    })

    df_melted = df.melt(
        id_vars=['Keyword Index', 'LLM Calls'],
        value_vars=['Context Tree Creation Time', 'Hierarchical Embedding Time'],
        var_name='Trace', value_name='Time (seconds)'
    )

    fig = px.line(
        df_melted, x='Keyword Index', y='Time (seconds)', color='Trace',
        title=f'Time Analysis of Hierarchical Embedding Pipeline<br>Total Time: {TIME_total:.2f}s',
        markers=True,
        color_discrete_map={
            'Context Tree Creation Time': 'orange',
            'Hierarchical Embedding Time': 'blue'
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            customdata=df['LLM Calls'],
            hovertemplate="<b>Keyword Index</b>: %{x}<br><b>Time (seconds)</b>: %{y:.2f}s<br><b>LLM Calls</b>: %{customdata}<extra></extra>"
        ) if trace.name == 'Context Tree Creation Time' else trace.update(
            hovertemplate="<b>Keyword Index</b>: %{x}<br><b>Time (seconds)</b>: %{y:.2f}s<extra></extra>"
        )
    )

    fig.add_hline(y=df['Context Tree Creation Time'].mean(), line_dash="dash", line_color="orange",
                  annotation_text=f'Avg Context Tree Time: {df["Context Tree Creation Time"].mean():.2f}s',
                  annotation_position="bottom right")
    fig.add_hline(y=df['Hierarchical Embedding Time'].mean(), line_dash="dash", line_color="blue",
                  annotation_text=f'Avg Embedding Time: {df["Hierarchical Embedding Time"].mean():.2f}s',
                  annotation_position="top right")

    fig.update_layout(xaxis_title='Keyword Index', yaxis_title='Time (seconds)', legend_title_text='Trace')

    os.makedirs(PATH_output_dir, exist_ok=True)
    fig.write_html(os.path.join(PATH_output_dir, 'interactive_time_analysis_plot.html'), auto_open=False)


def run(PATH_output_dir, domain, keywords, temperature=40, depth_cap=3,
        batch_query=True, no_history=True, log_time:bool=True):
    """Run the full pipeline for a list of keywords in a given domain.

    Args:
        PATH_output_dir (str): where to save all outputs
        domain (str): domain the keywords belong to (used for folder structure)
        keywords (list): list of keywords to process
        temperature (int): LLM temperature (0-100, lower = more deterministic)
        depth_cap (int): max depth of context tree
        batch_query (bool): send LLM queries in batches for speed
        no_history (bool): each LLM call is independent (no conversation history)
        log_time (bool): generate and update time analysis plot after each keyword
    """
    TIME_code_start = time.time()
    TIME_context_tree = []
    TIME_embedding_tree = []
    node_per_keyword_list = []

    for keyword in keywords:
        start = time.time()
        keyword = keyword.strip()

        print(f"\n{'-'*50} < {keyword} > from domain < {domain} > {'-'*50}")
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        os.makedirs(os.path.join(PATH_output_dir, domain), exist_ok=True)

        # Skip if keyword folder already exists in output directory
        keyword_path = os.path.join(PATH_output_dir, domain, keyword)
        if os.path.exists(keyword_path) and os.path.exists(os.path.join(keyword_path, "tree.json")):
            print(f"Skipping {keyword} — already processed.")
            continue

        # Initialize the pipeline for this keyword
        OBJ_HierarchEmbPipe = HierarchicalEmbPipeline(keyword, domain, BATCH_QUERY=batch_query)

        # Set output directory and generation config
        OBJ_HierarchEmbPipe.OBJContextTree.PATH_output_trees = PATH_output_dir
        OBJ_HierarchEmbPipe.OBJContextTree.generation_args['temperature'] = temperature / 100
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["batch_query"] = batch_query
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["no_history"] = no_history

        # Run the pipeline — builds tree, generates embeddings, computes final weighted embeddings
        t_ct, t_et, node_per_keyword = OBJ_HierarchEmbPipe.create_embedding(depth_cap)
        

        TIME_context_tree.append(t_ct)
        TIME_embedding_tree.append(t_et)
        node_per_keyword_list.append(node_per_keyword)

        TIME_code_total = time.time() - TIME_code_start

        if log_time:
            plot_time_analysis(
                TIME_context_tree,
                TIME_embedding_tree,
                TIME_code_total,
                os.path.join(PATH_output_dir, domain),
                node_per_keyword_list
            )

        print(f"Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total time: {(time.time() - start)/60:.2f} minutes")


if __name__ == "__main__":

    PATH_output_dir = "output_trees/"
    
    domains =  [
    "adj - comparative",
    "adj - superlative",
    "adj+ly_reg",
    "adj+ness_reg",
    "animal - shelter",
    "animal - sound",
    "animal - young",
    "antonyms - binary",
    "antonyms - gradable",
    "country - language",
    "hypernyms - animals",
    "hypernyms - misc",
    "hyponyms - misc",
    "male - female",
    "meronyms - member",
    "meronyms - part",
    "meronyms - substance",
    "name - nationality",
    "name - occupation",
    "noun - plural_irreg",
    "noun - plural_reg",
    "noun+less_reg",
    "over+adj_reg",
    "re+verb_reg",
    "synonyms - exact",
    "synonyms - intensity",
    "things - color",
    "un+adj_reg",
    "verb+able_reg",
    "verb+er_irreg",
    "verb+ment_irreg",
    "verb+tion_irreg",
    "verb_3pSg - Ved",
    "verb_Ving - 3pSg",
    "verb_Ving - Ved",
    "verb_inf - 3pSg",
    "verb_inf - Ved",
    "verb_inf - Ving"
  ]
    
    keywords_per_domain =  [
    [
      "huger",
      "prouder",
      "sad",
      "weaker"
    ],
    [
      "cruel",
      "dumbest",
      "happiest",
      "harshest",
      "healthiest",
      "hottest",
      "hungry",
      "noisiest",
      "purest",
      "riskiest",
      "sad",
      "strongest",
      "subtlest",
      "tastiest",
      "tiniest",
      "ugliest",
      "vaguest",
      "weakest"
    ],
    [
      "clinically",
      "creatively",
      "environmental",
      "important",
      "importantly",
      "increasing",
      "increasingly",
      "mentally",
      "obviously",
      "physically",
      "significantly"
    ],
    [
      "broken",
      "connected",
      "sad",
      "situated"
    ],
    [
      "burrow",
      "termite"
    ],
    [
      "cat",
      "roar",
      "songbird"
    ],
    [
      "cat"
    ],
    [
      "beginning",
      "below",
      "exhale",
      "forget",
      "inhale"
    ],
    [
      "extravert",
      "scarce"
    ],
    [
      "portuguese",
      "russian",
      "usa"
    ],
    [
      "dinosaur"
    ],
    [
      "croissant",
      "dessert",
      "pastry",
      "path"
    ],
    [
      "bottle",
      "doll",
      "gown",
      "haiku",
      "harassment",
      "knife",
      "lemon",
      "plastic",
      "weapon"
    ],
    [
      "boy",
      "brother",
      "cow",
      "dad",
      "father",
      "girl",
      "nephew",
      "sow"
    ],
    [
      "cat",
      "christian",
      "word"
    ],
    [
      "antler",
      "castle",
      "reverse",
      "typewriter",
      "womb"
    ],
    [
      "aluminium",
      "bottle",
      "box",
      "cocktail",
      "flour",
      "pastry",
      "plastic"
    ],
    [
      "dostoyevsky",
      "lavoisier",
      "russian",
      "tolstoi"
    ],
    [
      "tolstoi"
    ],
    [
      "academy",
      "century",
      "child",
      "formula",
      "opportunities",
      "story",
      "successes"
    ],
    [
      "developments",
      "example",
      "solution"
    ],
    [
      "child",
      "goal",
      "guileless",
      "path",
      "sleeveless",
      "tooth"
    ],
    [
      "enthusiastic",
      "overbooked",
      "overcharged",
      "overcompensated",
      "overconfident",
      "overcrowded",
      "overexposed",
      "overheated",
      "overinflated",
      "overpopulated",
      "overprotected",
      "overqualified",
      "overshadowed",
      "overspent",
      "overstimulated",
      "overstocked",
      "overtaken",
      "overturned",
      "painted",
      "stimulated",
      "strained",
      "stressed",
      "taken",
      "written"
    ],
    [
      "cognize",
      "create",
      "decorate",
      "define",
      "develop",
      "discover",
      "engage",
      "establish",
      "examine",
      "interpret",
      "introduce",
      "invest",
      "negotiate",
      "recalculate",
      "recognize",
      "recommend",
      "reconfigure",
      "recreate",
      "redevelop",
      "reestablish",
      "regenerate",
      "reinterpret",
      "reintroduce",
      "reinvest",
      "remarry",
      "renegotiate",
      "resubmit",
      "solve",
      "submit"
    ],
    [
      "arranged",
      "baby",
      "bicycle",
      "car",
      "child",
      "father",
      "hieroglyph",
      "kid",
      "loyal",
      "organized",
      "package",
      "part",
      "phone",
      "slaying",
      "wrong"
    ],
    [
      "afraid",
      "ask",
      "castle",
      "cat",
      "crave",
      "exhausted",
      "irritate"
    ],
    [
      "fridge",
      "potato"
    ],
    [
      "changed",
      "comfortable",
      "fortunate",
      "healthy",
      "reliable",
      "restricted",
      "successful",
      "sustainable",
      "unforgettable",
      "unsuccessful",
      "unsustainable",
      "used"
    ],
    [
      "adapt",
      "advise",
      "avoid",
      "believe",
      "contain",
      "definable",
      "discover",
      "discoverable",
      "disposable",
      "edit",
      "enjoy",
      "expect",
      "improve",
      "maintain",
      "manageable",
      "protect",
      "recognize",
      "renew",
      "replace",
      "replaceable",
      "represent",
      "survive",
      "sustainable",
      "understand",
      "understandable"
    ],
    [
      "achiever",
      "advertise",
      "advertiser",
      "bake",
      "beginner",
      "believe",
      "borrow",
      "choreograph",
      "compose",
      "deliver",
      "destroy",
      "develop",
      "discover",
      "eat",
      "entertain",
      "examine",
      "intrude",
      "intruder",
      "listen",
      "molest",
      "mourn",
      "offender",
      "skydive",
      "suffer",
      "sufferer"
    ],
    [
      "accomplish",
      "amend",
      "announce",
      "appoint",
      "assess",
      "develop",
      "disappoint",
      "embarrass",
      "encourage",
      "engage",
      "enhance",
      "enjoy",
      "enlighten",
      "enroll",
      "entertain",
      "establish",
      "fulfill",
      "harass",
      "harassment",
      "impair",
      "improve",
      "improvement",
      "infringe",
      "infringement",
      "invest",
      "involve",
      "punish",
      "redevelop",
      "redevelopment",
      "replace",
      "resent"
    ],
    [
      "accuse",
      "colonization",
      "colonize",
      "compile",
      "condensation",
      "configure",
      "consult",
      "customize",
      "degradation",
      "deprive",
      "determine",
      "examine",
      "install",
      "modernize",
      "obligation",
      "perspire",
      "prepare",
      "privatize",
      "realize",
      "restore",
      "stabilization",
      "stabilize",
      "utilize"
    ],
    [
      "added",
      "became",
      "believes",
      "considers",
      "contained",
      "created",
      "decides",
      "described",
      "develops",
      "followed",
      "happened",
      "located",
      "occurred",
      "operates",
      "performed",
      "performs",
      "provided",
      "remained",
      "replaced",
      "replaces",
      "sent",
      "suggests"
    ],
    [
      "adding",
      "advertises",
      "allowing",
      "appearing",
      "believes",
      "believing",
      "containing",
      "discovering",
      "exists",
      "explaining",
      "explains",
      "follows",
      "happening",
      "improves",
      "improving",
      "including",
      "involves",
      "losing",
      "occurring",
      "operating",
      "performs",
      "providing",
      "remaining",
      "representing",
      "sitting",
      "suggesting",
      "suggests",
      "teaches",
      "thanking",
      "thanks"
    ],
    [
      "added",
      "adding",
      "agreed",
      "allowed",
      "allowing",
      "appearing",
      "became",
      "contained",
      "continuing",
      "described",
      "failing",
      "followed",
      "improved",
      "improving",
      "including",
      "introducing",
      "located",
      "losing",
      "marrying",
      "operating",
      "performed",
      "provided",
      "providing",
      "remained",
      "replaced",
      "replacing",
      "taught",
      "uniting"
    ],
    [
      "accept",
      "add",
      "agrees",
      "avoid",
      "become",
      "believe",
      "believes",
      "contain",
      "create",
      "creates",
      "describe",
      "develop",
      "develops",
      "enjoy",
      "follows",
      "improve",
      "improves",
      "involve",
      "maintain",
      "operate",
      "operates",
      "protect",
      "protects",
      "remember",
      "understand"
    ],
    [
      "add",
      "added",
      "attend",
      "became",
      "become",
      "believe",
      "create",
      "created",
      "described",
      "develop",
      "discover",
      "discovered",
      "enjoy",
      "establish",
      "expect",
      "followed",
      "improve",
      "improved",
      "introduce",
      "involve",
      "located",
      "performed",
      "provided",
      "remained",
      "replaced",
      "understand"
    ],
    [
      "achieving",
      "add",
      "adding",
      "allowing",
      "appearing",
      "attend",
      "avoiding",
      "become",
      "believe",
      "believing",
      "contain",
      "containing",
      "create",
      "develop",
      "encourage",
      "enjoy",
      "establish",
      "existing",
      "expect",
      "happening",
      "improve",
      "improving",
      "including",
      "involve",
      "learn",
      "maintain",
      "operate",
      "operating",
      "preventing",
      "protect",
      "protecting",
      "providing",
      "sitting",
      "understand"
    ]
  ]


    for i in range(len(domains)):

        run(PATH_output_dir, domains[i], keywords_per_domain[i])

    # ── Single domain run (for testing) ──────────────────────────────────────
    
    # keywords = ['corner','computer','phone','use']
    # domain = "test1 - test2"

    # run(PATH_output_dir, domain, keywords)

    # ── Full BATS dataset run ─────────────────────────────────────────────────
    # Uncomment below to run for all files and keywords in BATS dataset.
    # BATS files are tab-separated: left column = keyword, right column = variants.
    # We take only the first variant per line (e.g. dad-mom, not mum).

    # import os
    # BATS_PATH = "BATS_3.0"
    # PATH_output_dir = "output_trees/"

    # for category in sorted(os.listdir(BATS_PATH)):                          # e.g. 3_Encyclopedic_semantics
    #     category_path = os.path.join(BATS_PATH, category)
    #     if not os.path.isdir(category_path):
    #         continue

    #     for txt_file in sorted(os.listdir(category_path)):                   # e.g. E10 [male - female].txt
    #         if not txt_file.endswith(".txt"):
    #             continue

    #         # Extract clean domain name from "E10 [male - female].txt" -> "male - female"
    #         domain = txt_file.split("[")[1].split("]")[0].strip()

    #         keywords = []
    #         with open(os.path.join(category_path, txt_file), "r") as f:
    #             for line in f:
    #                 parts = line.strip().split("\t")
    #                 if len(parts) != 2:
    #                     continue
    #                 keywords.append(parts[0].strip().lower())   # left side only (e.g. actor, king, man)
    #                 keywords.append(parts[1].split("/")[0].strip().lower())  # first female variant only

    #         run(PATH_output_dir, domain, keywords)