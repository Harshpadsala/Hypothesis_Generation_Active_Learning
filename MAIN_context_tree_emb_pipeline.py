## This is the main file to run the Hierarchical Context Tree Embedding Pipeline


'''
What this file do: 

Hierarchical Context Tree Embedding Pipeline

In simple words, the script:

Takes a list of keywords
Builds a context tree for each keyword using an LLM
Generates hierarchical embeddings for the tree
Measures time taken
Creates an interactive Plotly graph showing performance
Saves results and plots to output directory


There are 2 functions :
1. plot time analysis
2. run 
(3). main



Thoughts :





Work done : 




Work remaining :





Problem and possible solutions :





'''

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1, 2, 3"
import time
import pandas as pd # type: ignore
import plotly.express as px # type: ignore
import plotly.graph_objects as go # type: ignore

from hierarchical_embedding_pipeline import HierarchicalEmbPipeline

def plot_time_analysis(TIME_context_tree, TIME_embedding_tree,  TIME_total: float, PATH_output_dir:str, node_per_keyword: list):
    """ 
    Function that plots the TIME_context_tree and TIME_embedding_tree as an interactive line plot using Plotly Express.
    The plot includes hover tooltips showing the number of LLM calls for the Context Tree Creation Time.
    The final plot is saved as a standalone HTML file.
    """
    # Create a DataFrame for Plotly
    df = pd.DataFrame({
        'Keyword Index': range(len(TIME_context_tree)),
        'Context Tree Creation Time': TIME_context_tree,
        'Hierarchical Embedding Time': TIME_embedding_tree,
        'LLM Calls': node_per_keyword
    })

    # Melt the DataFrame to have a long format for easier plotting of multiple lines
    df_melted = df.melt(id_vars=['Keyword Index', 'LLM Calls'], 
                        value_vars=['Context Tree Creation Time', 'Hierarchical Embedding Time'],
                        var_name='Trace', value_name='Time (seconds)')

    # Create the line plot
    fig = px.line(df_melted, x='Keyword Index', y='Time (seconds)', color='Trace',
                  title=f'Time Analysis of Hierarchical Embedding Pipeline<br>Total Time: {TIME_total:.2f}s',
                  markers=True,
                  color_discrete_map={
                      'Context Tree Creation Time': 'orange',
                      'Hierarchical Embedding Time': 'blue'
                  })

    # Customize hover data for the 'Context Tree Creation Time' trace
    fig.for_each_trace(
        lambda trace: trace.update(customdata=df['LLM Calls'],
                                   hovertemplate="<b>Keyword Index</b>: %{x}<br>" +
                                                 "<b>Time (seconds)</b>: %{y:.2f}s<br>" +
                                                 "<b>LLM Calls</b>: %{customdata}<extra></extra>")
        if trace.name == 'Context Tree Creation Time' else trace.update(
            hovertemplate="<b>Keyword Index</b>: %{x}<br>" +
                          "<b>Time (seconds)</b>: %{y:.2f}s<extra></extra>"
        )
    )

    # Calculate and add average lines
    avg_context_time = df['Context Tree Creation Time'].mean()
    avg_embedding_time = df['Hierarchical Embedding Time'].mean()

    fig.add_hline(y=avg_context_time, line_dash="dash", line_color="orange",
                  annotation_text=f'Avg Context Tree Time: {avg_context_time:.2f}s', 
                  annotation_position="bottom right")
    fig.add_hline(y=avg_embedding_time, line_dash="dash", line_color="blue",
                  annotation_text=f'Avg Embedding Time: {avg_embedding_time:.2f}s', 
                  annotation_position="top right")

    # Update layout
    fig.update_layout(
        xaxis_title='Keyword Index',
        yaxis_title='Time (seconds)',
        legend_title_text='Trace'
    )

    # Save to HTML
    os.makedirs(PATH_output_dir, exist_ok=True)
    PATH_plot = os.path.join(PATH_output_dir, 'interactive_time_analysis_plot.html')
    fig.write_html(PATH_plot, auto_open=False)


def run(PATH_output_dir, domain, keywords, temperature=40, num_trees=1, depth_cap=3,
        batch_query=True, no_history=True, log_time: bool=True):
    
    '''
    PATH_output_dir - Directory path where generated trees, embeddings, and plots will be saved.
    domain	    Category or topic that the keywords belong to (used for organizing outputs).
    keywords	List of words/topics for which the context trees and embeddings will be generated.
    temperature	LLM randomness level for generating context tree nodes (higher = more diverse results).
    num_trees	Number of context trees to generate per keyword.
    depth_cap	Maximum depth allowed for the context tree.
    batch_query	Whether to send multiple LLM queries in batches instead of one-by-one.
    no_history	Whether each LLM query should be independent (no conversation history).
    log_time	Whether to generate and update the time analysis plot.



    PURPOSE: Controls the entire pipeline execution
        INPUTS:
        PATH_output_dir: where to save all outputs
        domain: the scientific domain (e.g., "Material Science")
        keywords: list of concepts to explore
        temperature: LLM creativity (0-100, lower = deterministic)
        num_trees: how many variations to generate per keyword
        depth_cap: how deep to explore the tree 
        batch_query: use batch processing for speed
        no_history: forget previous context (cheaper computation)
        log_time: whether to track and plot timing

        FLOW:
        1. Loop through each keyword
        2. Create HierarchicalEmbPipeline object
        3. Configure LLM parameters
        4. Call create_embedding() to do everything
        5. Collect timing data
        6. Generate visualizations

        KEY INSIGHT: This is the "conductor" - it tells other files what to do
    '''

    TIME_code_start = time.time() # starting time 
    TIME_context_tree = [] # context tree building time 
    TIME_embedding_tree = [] # embedding generating time
    node_per_keyword_list = [] # node per keyword 

    for keyword in keywords:
        keyword = keyword.strip()
        os.makedirs(PATH_output_dir + '/' + domain, exist_ok=True) # Create output directory

        print("\n\t\t", "-"*50, " <", keyword, "> From Domain - <", domain, "> ", "-"*50, "\n")
        
        if keyword in (os.listdir(PATH_output_dir + '/' + domain)): # skip if keyword already processed 
            print(f"\n\t\t Skipping {keyword} as it already exists in the output directory.")
            continue

        # Create a pipeline object for this keyword and domain
        OBJ_HierarchEmbPipe = HierarchicalEmbPipeline(keyword, domain, BATCH_QUERY=True)

        # Set where the generated context trees will be saved
        OBJ_HierarchEmbPipe.OBJContextTree.PATH_output_trees = PATH_output_dir

        # ---- Configure LLM / generation settings ----

        # Set temperature for text generation (controls randomness)
        OBJ_HierarchEmbPipe.OBJContextTree.generation_args['temperature'] = temperature/100

        # Whether LLM queries should be sent in batches
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["batch_query"] = batch_query

        # Whether each LLM call should be independent (no conversation history)
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["no_history"] = no_history


        # ---- Run the main pipeline ----
        # This function:
        # 1. Builds the context tree
        # 2. Generates embeddings for the tree
        # 3. Returns timing info and number of nodes created
        t_ct, t_et, node_per_keyword = OBJ_HierarchEmbPipe.create_embedding(num_trees, depth_cap)

        # ---- Store timing and node information ----

        # Save context tree creation time
        TIME_context_tree.append(t_ct)

        # Save embedding generation time
        TIME_embedding_tree.append(t_et)

        # Save number of nodes created for this keyword
        # node_per_keyword_list.extend(node_per_keyword)
        node_per_keyword_list.append(node_per_keyword)


        # ---- Calculate total runtime so far ----
        TIME_code_total = time.time() - TIME_code_start


        # Create path where plots will be saved
        PATH_output_plots = os.path.join(PATH_output_dir, domain)


        # ---- Plot time analysis if enabled ----
        # This updates a graph showing time taken for each keyword
        if log_time:
            plot_time_analysis(
                TIME_context_tree,
                TIME_embedding_tree,
                TIME_code_total,
                PATH_output_plots,
                node_per_keyword_list
            )

if __name__ == "__main__":
    PATH_output_dir = "output_trees"
    PATH_keywords_file = "/home/hpadsala/Research/Hypothesis_Generation_Active_Learning/BATS_3.0/3_Encyclopedic_semantics/E10 [male - female].txt" # static path 
    # domain = os.path.basename(PATH_keywords_file).split(".")[0]

    keywords = ['boar']
    # keywords = ['actor', 'actress', 'batman', 'batwoman']
    domain = "gender_noun"

    run(PATH_output_dir, domain, keywords)
    

    # with open(PATH_keywords_file, 'r') as f:
    #     keywords = f.readlines()
    keywords = ['boar']
    # keywords = ['actor', 'batman', 'boar', 'boy', 'brother', 'buck', 'bull', 
    #             'businessman', 'chairman', 'dad', 'daddy', 'duke', 'emperor',
    #              'father', 'fisherman', 'fox', 'gentleman', 'god', 'grandfather', 
    #              'grandpa', 'grandson', 'groom', 'headmaster', 'heir', 'hero',
    #              'hound', 'husband', 'king', 'lion', 'man', 'manager',
    #              'mister', 'murderer', 'nephew', 'poet', 'policeman', 
    #              'prince', 'ram', 'rooster', 'sculptor', 'sir',
    #              'son', 'stallion', 'stepfather', 'superman', 'tiger',
    #              'uncle', 'valet', 'waiter', 'webmaster']
    
    domain = "gender noun"
    # run(PATH_output_dir, domain, keywords)