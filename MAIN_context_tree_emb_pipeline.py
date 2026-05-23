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
from datetime import datetime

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

        start = time.time()
        print(f"{keyword} Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        keyword = keyword.strip()
        os.makedirs(PATH_output_dir + '/' + domain, exist_ok=True) # Create output directory

        print("\n\t\t", "-"*50, " <", keyword, "> From Domain - <", domain, "> ", "-"*50, "\n")
        
        if keyword in (os.listdir(PATH_output_dir + '/' + domain)): # skip if keyword already processed 
            print(f"\n\t\t Skipping {keyword} as it already exists in the output directory.")
            continue

        # Create a pipeline object for this keyword and domain
        OBJ_HierarchEmbPipe = HierarchicalEmbPipeline(keyword, domain, BATCH_QUERY=True)

        print(1)

        # Set where the generated context trees will be saved
        OBJ_HierarchEmbPipe.OBJContextTree.PATH_output_trees = PATH_output_dir
        print(2)


        # ---- Configure LLM / generation settings ----

        # Set temperature for text generation (controls randomness)
        OBJ_HierarchEmbPipe.OBJContextTree.generation_args['temperature'] = temperature/100


        # Whether LLM queries should be sent in batches
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["batch_query"] = batch_query

        # Whether each LLM call should be independent (no conversation history)
        OBJ_HierarchEmbPipe.MODEL_ARGS_gen_llm["no_history"] = no_history

        print(3)

        # ---- Run the main pipeline ----
        # This function:
        # 1. Builds the context tree
        # 2. Generates embeddings for the tree
        # 3. Returns timing info and number of nodes created
        t_ct, t_et, node_per_keyword = OBJ_HierarchEmbPipe.create_embedding(num_trees, depth_cap)
        print(4)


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
        print(6)
        if log_time:
            plot_time_analysis(
                TIME_context_tree,
                TIME_embedding_tree,
                TIME_code_total,
                PATH_output_plots,
                node_per_keyword_list
            )

        print(7)
        print(f"Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total time: {(time.time() - start)/60:.2f} minutes")


if __name__ == "__main__":
    PATH_output_dir = "output_trees/"
    # PATH_keywords_file = "/home/hpadsala/Research/Hypothesis_Generation_Active_Learning/BATS_3.0/3_Encyclopedic_semantics/E10 [male - female].txt" 
    # domain = os.path.basename(PATH_keywords_file).split(".")[0]


    # keywords = ['player', 'deaths']
    # domain = "animal - young"
    domains = ['meronyms - substance','meronyms - member','meronyms - part','synonyms - intensity','antonyms - gradable','antonyms - binary']
    keywords_list = [
       

        ['atomic_number_8', 'zinc', 'bread', 'medicine', 'plank', 'tiles', 'turkish_boxwood', 'flesh', 'alcohol', 'grass', 'beach', 'bottle', 'lawn', 'snow', 'body', 'hair', 'yogurt', 'pastry', 'atomic_number_26', 'glacier', 'gelatin', 'milk', 'gas', 'fruit', 'nougat', 'house', 'canvas', 'bronze', 'omelette', 'plastic', 'wine', 'wall', 'ocean', 'shingles', 'tin', 'grapes', 'pill', 'butter', 'denim', 'aluminium', 'beard', 'cocktail', 'candy', 'cementite', 'atomic_number_14', 'silicon', 'syrup', 'vapour', 'cocoa_bean', 'spoon', 'oxygen', 'vapor', 'yeast', 'stones', 'alpha_iron', 'wood', 'egg', 'carbon', 'bones', 'polymer', 'wig', 'flour', 'coal', 'snowflake', 'paper', 'si', 'cacao', 'h2o', 'sugar', 'drug', 'pearlite', 'alloy', 'clothing', 'flake', 'cement', 'water_vapour', 'eggs', 'silicone', 'water_ice', 'mirror', 'jam', 'boots', 'atmosphere', 'bean', 'china', 'molasses', 'table', 'clay', 'cheese', 'bag', 'cocoa', 'sea', 'copper', 'concrete', 'gold', 'h', 'icicle', 'water_vapor', 'desk', 'flag', 'oil', 'grape', 'atomic_number_29', 'jeans', 'berries', 'honey', 'doorknob', 'pebbles', 'iron_carbide', 'water', 'juice', 'cardboard', 'box', 'sand', 'chocolate', 'diamond', 'leather', 'cloud', 'cu', 'penny', 'snowflakes', 'rocks', 'ferrite', 'board', 'roof', 'fe', 'cacao_bean', 'nuts', 'nickel', 'ozone', 'bowl', 'silver', 'steel', 'o', 'lens', 'ice', 'wire', 'iron', 'hydrogen', 'fabric', 'atomic_number_1', 'metal', 'glass', 'filling', 'bricks', 'money', 'boxwood', 'nitrogen', 'mud'],

        ['church', 'society', 'team', 'shrubbery', 'senate', 'procession', 'web-site', 'troop', 'cast', 'family', 'method_of_accounting', 'accounting_system', 'community', 'pack', 'train', 'group', 'text', 'college', 'division', 'company', 'kitten', 'galaxy', 'relationship', 'parishioner', 'audience', 'website', 'house', 'country', 'sheep', 'calf', 'page', 'lion', 'couple', 'cat', 'hive', 'trio', 'senator', 'class', 'tree', 'car', 'army', 'party', 'antology', 'murder', 'police', 'province', 'pounce', 'accounting', 'soldier', 'litter', 'wood', 'player', 'grove', 'listener', 'congregation', 'band', 'choir', 'fish', 'university', 'herd', 'word', 'christian', 'rabble', 'person', 'jury', 'horde', 'collection', 'alphabet', 'battle_group', 'acrobat', 'musician', 'notebook', 'wolf', 'world', 'staff', 'citizen', 'nomad', 'paragraph', 'employee', 'star', 'troupe', 'universe', 'student', 'glaring', 'flower', 'school', 'album', 'spouse', 'library', 'shrub', 'platoon', 'bee', 'flock', 'book', 'county', 'business', 'forest', 'stand', 'bunch', 'orchestra', 'letter', 'colony', 'singer', 'unit', 'shelf', 'nest', 'goose', 'antelope', 'cattle', 'state', 'clutter', 'club', 'quartet', 'bird', 'sentence', 'secretary', 'crow', 'elephant', 'policeman', 'swarm', 'pride', 'member', 'constellation', 'juror', 'citizenry', 'duo', 'cow', 'parish', 'bouquet', 'clowder', 'song', 'drift', 'photo', 'gaggle'],

        ['mullion', 'hr', 'horn_button', 'doorjamb', 'g', 'scut', 'radiator', 'keister', 'gun-sight', 'early-morning_hour', 'dark_meat', 'deciliter', 'anti-sway_bar', 'drumstick', 'morn', 'radio_set', 'uropygium', 'even', 'reverse_gear', 'millilitre', 'pennon', 'petrol', 'shirt', 'quill', 'mcg', 'taproom', 'knife_edge', 'cubic_centimetre', 'trigger', 'feather', 'gluteus', 'ab', 'fruit', 'web', 'line', 'landing_place', 'wireless', 'haunch', 'tower', 'plastron', 'cat', 'shilling', 'dollar', 'perigonium', 'midnight', 'glenoid_fossa', 'exhaust_valve', 'ml', 'mediastinum', 'first_gear', 'doorpost', 'crust', 'buttons', 'inguen', 'gas_pedal', 'anther', 'deltoid', 'high_gear', 'fowl', 'church_tower', 'plumage', 'glove', 'peak', 'orthography', 'quintal', 'back', 'saloon', 'stabilizer', 'shaft', 'spurious_wing', 'spout', 'fanny', 'backspace_key', 'tailpipe', 'tread', 'arteria_circumflexa_scapulae', 'petal', 'apsis', 'microsecond', 'gall_bladder', 'colic_artery', 'plume', 'soundboard', 'threshold', 'envelope', 'endometrium', 'fallopian_tube', 'carpel', 'air_bag', 'grip', 'mirror', 'gram', 'uterine_cervix', 'kb', 'centiliter', 'car_window', 'muzzle', 'oviduct', 'stair', 'sec', 'shoulder_bone', 'cartridge_ejector', 'frame', 'dag', 'verse_line', 'receiving', 'preen', 'paws', 'jamb', 'alula', 'piano_damper', 'metric_grain', 'soft_pedal', 'gigabit', 'cartridge_holder', 'eyes', 'ng', 'twelve_noon', 'guard', 'dock', 'viewfinder', 'cc', 'noontide', 'axillary_fossa', 'firing_chamber', 'apartment', 'pectus', 'haft', 'deadbolt', 'petals', 'hypochondrium', 'line_of_verse', 'extension', 'auto_accessory', 'reverse', 'psrt', 'berries', 'bema', 'pectoral', 'radio_receiver', 'cervix', 'quarter-hour', 'doorlock', 'teres_muscle', 'gasoline', 'academia', 'sacristy', 'fundament', 'thoracic_vein', 'pie', 'third', 'noonday', 'footage', 'bedroom', 'motor_horn', 'low_gear', 'talon', 'midriff', 'hundredweight', 'rood_screen', 'centner', 'picosecond', 'poetic_rhythm', 'dress', 'sleeve', 'mg', 'derriere', 'buffer', 'arteria_circumflexa_humeri', 'tripod', 'display', 'paw', 'great_hall', 'behind', 'belt', 'filling', 'harbour', 'screen', 'cubic_millimeter', 'mil', 'corner', 'waistline', 'air', 'punctuation', 'breastbone', 'button', 'decagram', 'gunlock', 'chest_cavity', 'bodice', 'whiskers', 'butt', 'shift', 'exhaust_manifold', 'kbit', 'tuner', 'veil', 'dekagram', 'fur', 'backspace', 'articulatio_humeri', 'hip', 'car_door', 'donjon', 'seaport', 'stairhead', 'third_gear', 'stamen', 'foot', 'shirttail', 'armrests', 'thoracic_cavity', 'canto', 'cellblock', 'tip', 'myriagram', 'shift_key', 'accelerator', 'withers', 'hinge', 'seat_belt', 'fret', 'icing', 'feet', 'jewellery', 'pecs', 'apse', 'dickey', 'dockage', 'antler', "bird's_foot", 'compartment', 'inlet_manifold', 'receiver', 'hindquarters', 'min', 'milligram', 'car', 'can', 'presbytery', 'kilogram', 'perigone', 'transept', 'acromial_process', 'cartridge_remover', 'slide_fastener', 'sequence', 'shot', 'day', 'sounding', 'chapel', 'dl', 'gm', 'dungeon', 'hg', 'hood', 'hectogram', 'narthex', 'latissimus_dorsi', 'metric_hundredweight', 'daylight', 'lat', 'cheek', 'cent', 'coat', 'pistil', 'jewel', 'keyboard', 'navel', 'gun', 'silencer', 'trunk', 'xiphoid_process', 'shoulder_blade', 'choir', 'nave', 'filter', 'posterior', 'fender', 'femtosecond', 'side', 'axillary_artery', 'glenoid_cavity', 'gynostegium', 'ejector', 'movement', 'vane', 'windowpane', 'millisecond', 'mouthpiece', 'cubic_centimeter', 'teres', 'calyx', 'filename', 'remover', 'bit', 'acromion', 'cock', 'punctuation_mark', 'morning_time', 'anchorage_ground', 'luggage', 'giblet', 'keep', 'uterine_tube', 'small', 'gear', 'landing', 'doorcase', 'hold', 'pommel', 'stone', 'accessory', 'tail_end', 'brush', 'scapula', 'giblets', 'cheese', 'cartridge_extractor', 'wishbone', 'lady_chapel', 'flower', 'knob', 'lock', 'hood_ornament', 'forenoon', 'milliliter', 'floral_envelope', 'sunroof', 'sternum', 'dorsal_vertebra', 'spelling', 'rime', 'flag', 'car_horn', 'anti-sway', 'centilitre', 'sounding_board', 'car_seat', 'vestry', 'belly', 'deltoid_muscle', 'stem', 'bolt', 'cartridge', 'typewriter_keyboard', 'zip_fastener', 'flexible_joint', 'quarter', 'zipper', 'neb', 'gasoline_engine', 'tooth', 'high', 'gladiolus', 'musculus_deltoideus', 'pane_of_glass', 'musculus_pectoralis', 'half-hour', 'second', 'bristle', 'amen_corner', 'loins', 'buns', 'receiving_set', 'gluteus_muscle', 'thoracic_aorta', 'petrol_engine', 'prosody', 'omphalos', 'suspension_system', 'pantry', 'telephone', 'bird', 'credits', 'thigh', 'barroom', 'gunstock', 'diaphragm', 'cubic_millimetre', 'attosecond', 'roof', 'myg', 'point', 'movie', 'kilobit', 'verse', 'muffler', 'quill_feather', 'minute', 'mechanism', 'axilla', 'myometrium', 'wire', 'riser', 'doorsill', 'horn', 'wing', 'metal', 'suspension', 'tableware', 'glass', '60_minutes', 'castle', 'decigram', 'automobile_horn', 'sash_fastener', 'glute', 'guitar', 'church', 'ribbon', '30_minutes', 'set', 'scene', 'kitchenette', 'bus', 'view_finder', 'fingerboard', 'waist', 'docking_facility', 'helve', 'manubrium', 'piano_action', 's', 'body', 'nates', 'bill', 'pastry', 'backspacer', 'bum', 'gas', 'piano', 'grain', 'arteria_uterina', 'staircase', 'typewriter', 'lights-out', 'bead', 'hammer', 'doppelzentner', 'driver', 'hindgut', 'grille', 'docking', 'abdominal_cavity', 'typewriter_carriage', 'rood', 'telephone_receiver', 'ovary', 'damper_block', 'pectoralis', 'flower_petal', 'poem', 'axillary_cavity', 'pedal', 'gut', 'exhaust', 'pad', 'police', 'space_bar', 'line_of_poetry', 'harbor', 'gluteal_artery', 'jail_cell', 'time', 'leg', 'frets', 'teapot', 'corpus_sternum', 'safety_lock', 'pecker', 'kitchen', 'engine', 'cl', 'safety', 'action_mechanism', 'word_division', 'stanza', 'radio_transmitter', 'pocket', 'thoracic_vertebra', 'landing_stage', 'holder', 'forte', 'bathroom', 'tabletop', 'bar', 'university', 'tea_filter', 'fin', 'fall-board', 'arteria_glutes', 'ass', 'hyphenation', 'credit', 'zip', 'rhyme', 'belly_button', 'mb', 'amplifier', 'gunsight', 'stock', 'tumbler', 'platina', 'luggage_compartment', 'armrest', 'kg', 'sac', 'apple', 'pub', 'cutting_edge', 'nanogram', 'car_mirror', 'dg', 'chlamys', 'table', 'umbilicus', 'flight_feather', 'megabit', 'gramme', 'window', 'sustaining', 'bag', 'episode', 'calamus', 'second_joint', 'buttocks', 'hind_end', 'pegs', 'placenta', 'gold', 'arse', 'minutes', 'rhythmic_pattern', 'tab', 'lumbar_vertebra', 'morning', 'uropygial', 'spare_tire', 'midsection', 'nanosecond', 'afternoon', 'backside', 'circumflex_scapular_artery', 'daytime', 'subtitles', 'cowl', 'bumper', 'shock_absorber', 'glazing', "parson's_nose", 'noon', 'rear_end', 'window_sash', 'cowling', 'amen', 'cartridge_clip', 'step', 'sash_lock', 'toilet', 'midafternoon', 'comb', 'dorsum', 'caption', 'nighttime', 'firing_mechanism', 'sepal', 'high_noon', 'finder', 'arteria_axillaris', 'omphalus', 'foible', 'rump', 'conductor', 'facility', 'prat', 'gun_chamber', 'leaf', 'jail', 'hooter', 'caul', 'hemline', 'uterine_cavity', 'turret', 'gemstone', 'shower_room', 'middle', 'teeth', 'tush', 'beads', 'rib_cage', 'preen_gland', 'abdominal', 'key', 'stomach', 'pane', 'silver', 'abdomen', 'love_handle', 'window_frame', 'room', 'base', 'torso', 'dickie', 'stigma', 'groin', 'perianth', 'ginmill', 'typewriter_ribbon', 'bumper_guard', 'wishing_bone', 'mbit', 'abdominal_muscle', 'abdominal_aorta', 'deer', 'soft', 'rear_window', 'lid', 'rotator_cuff', 'serratus', 'carriage', 'running_board', 'msec', 'string', 'railcar', 'uropygial_gland', 'gun_muzzle', 'rear', 'byte', 'window_glass', 'furcula', 'hour', 'haven', 'chamber', 'vena_thoracica', 'bonnet', 'corona', 'pence', 'name', 'embryonic_membrane', 'twelve', 'college', 'neckline', 'door', 'bottom', 'catch', 'arteria_colica', 'magazine', "pope's_nose", 'gun_barrel', 'institute', 'stern', 'deck', 'tab_key', 'shirtfront', 'legs', 'decilitre', 'seat', 'chancel', 'shirtsleeve', 'peg', 'chest', 'doorstep', 'night', 'evening', 'cushion', 'feathers', 'sunshine-roof', 'abdominal_wall', 'saddle', 'headrest', 'cervix_uteri', 'strings', 'dicky', 'breast', 'dkg', 'bellybutton', 'head_restraint', 'gun_trigger', 'shoulder', 'barrel', 'late-night_hour', 'microgram', 'collar', '15_minutes', 'transmitter', 'gluteal_muscle', 'croup', 'pintle', 'barb', 'prison_cell', 'gramm', 'pinion', 'throttle', 'loud', 'oyster', 'sustaining_pedal', 'bastard_wing', 'tailfin', 'dark', 'rest', 'midday', 'living_room', 'doorframe', 'fallboard', 'detector', 'windowsill', 'seatbelt', 'syrinx', 'sanctuary', 'demodulator', 'altar', 'armpit', 'hilt', 'chair', 'glove_compartment', 'bowel', 'fastener', 'uterine_artery', 'tail_fin', 'dial', 'tooshie', 'croupe', 'anchorage', 'clip', 'gem', 'window_lock', 'radio', 'radiator_grille', 'exhaust_system', 'exhaust_pipe', 'shirt_button', 'accelerator_pedal', 'style', 'stand', 'venter', 'nib', 'gland', 'carat', 'floorboard', 'seafront', 'action', 'gallbladder', 'loud_pedal', 'paunch', 'eventide', 'moat', 'kilo', 'shoulder_joint', 'tail', 'case', 'safety_catch', 'casing', 'sash', 'air_sac', 'obolus', 'circumflex_humeral_artery', 'womb', 'slide', 'piano_keyboard', 'small_hours', 'side_chapel', 'beak', 'antlers', 'cell', 'sword', 'intestine', 'handgrip', 'handle', 'sound_hole', 'automobile_engine', 'board', 'floral_leaf', 'keyhole', 'sonata', 'automobile_trunk', 'claws', 'extractor', 'stabilizer_bar', 'clavier', 'gate', 'seats', 'shank', 'backrest', 'litre', 'tonne', 'area_of_cardiac_dullness', 'shock', 'serratus_muscles', 'buttock', 'thorax', 'head', 'pectoral_muscle', 'corolla', 'lights', 'blade'],

        ['giggle', 'delectable', 'tiresome', 'soused', 'flaming', 'supplicate', 'snicker', 'hate', 'desperate', 'jaguar', 'torture', 'pneumonia', 'fiesta', 'snigger', 'detest', 'agony', 'trapped', 'irritate', 'tiger', 'grievous', 'rapt', 'pamper', 'fanaticism', 'tasty', 'lamentable', 'stricken', 'excited', 'ask', 'hopeless', 'screech', 'ambrosial', 'adore', 'starved', 'exhilarating', 'provocative', 'torment', 'dripping', 'ho-hum', 'disdain', 'enraged', 'painful', 'ingenious', 'fiery', 'bewildered', 'remorseful', 'innovatory', 'house', 'raifall', 'pray', 'dinner', 'stimulating', 'screeching', 'sick', 'rain', 'banquet', 'ill', 'warm', 'confused', 'moving', 'afflicted', 'tired', 'melancholy', 'lion', 'aggrivated', 'yummy', 'ocean', 'stiff', 'care', 'thriving', 'execrate', 'cat', 'eat', 'lake', 'disastrous', 'unworthy', 'chuckle', 'antipathetic', 'horrified', 'demiurgic', 'horse', 'bad', 'deviceful', 'terrified', 'steam', 'sizzling', 'panther', 'deluge', 'unfortunate', 'scorn', 'sniffles', 'miserable', 'regrettable', 'exhilarative', 'terrible', 'lust', 'thrilling', 'poorly', 'prospering', 'nap', 'coddle', 'dull', 'leopard', 'drizzle', 'madden', 'shower', 'scarper', 'originative', 'agitated', 'stirring', 'palace', 'abominate', 'soaking', 'hungry', 'ravenous', 'meal', 'delicious', 'flourishing', 'infatuate', 'essential', 'enrage', 'flee', 'wringing-wet', 'vital', 'ire', 'famished', 'rousing', 'awful', 'chortle', 'enraptured', 'heady', 'fond', 'worship', 'fetishize', 'irate', 'hero-worship', 'immediately', 'irksome', 'scrumptious', 'suffering', 'hunger', 'cry', 'sopping', 'slumber', 'like', 'desponding', 'saturated', 'afraid', 'wretched', 'prosperous', 'exciting', 'inventive', 'intriguing', 'promptly', 'exhausted', 'tragic', 'run', 'peckish', 'sorrowful', 'feast', 'loath', 'abhor', 'potent', 'tedious', 'averse', 'fearful', 'loth', 'desparate', 'lost', 'luscious', 'ecstatic', 'super', 'pony', 'rapturous', 'woeful', 'inspiring', 'roar', 'fly', 'sodden', 'sea', 'despairing', 'shriek', 'straightaway', 'forlorn', 'sultry', 'unhappy', 'wearisome', 'eye-popping', 'exhilarant', 'white-hot', 'loathe', 'original', 'intoxicating', 'jog', 'petrified', 'idolize', 'opposed', 'mad', 'forceful', 'dislike', 'seething', 'drenched', 'pain', 'despondent', 'sensual', 'incense', 'soon', 'innovative', 'indulge', 'snack', 'umbrage', 'doze', 'laugh', 'toothsome', 'titter', 'powerful', 'soaked', 'indisposed', 'monkey', 'strong', 'abominable', 'unspeakable', 'sleep', 'zealotry', 'despise', 'interesting', 'entreat', 'crave', 'starve', 'starving', 'dreadful', 'hot', 'nervous', 'sad', 'crush', 'guilty', 'antipathetical', 'soppy', 'heated', 'arresting', 'fanatism', 'happy', 'panicky', 'infuriate', 'drained', 'indispensable', 'atrocious', 'contemn', 'necessary', 'mouth-watering', 'required', 'creative', 'red-hot', 'outraged', 'furious', 'angry', 'robust', 'beg', 'boring', 'well', 'faith', 'implore', 'gorilla', 'idolise', 'love', 'revere', 'scream', 'rhapsodic', 'damp', 'scared', 'heavenly', 'deadening', 'torrid', 'pleasant-tasting', 'want', 'innovational', 'booming', 'thirst', 'castle', 'insist', 'spoil', 'guffaw'],

        ['impoverished', 'stripped', 'careless', 'dwarfish', 'scraggy', 'tall', 'atypical', 'rheumy', 'inarticulate', 'momentary', 'lax', 'clean', 'plane', 'undefined', 'tight', 'napped', 'tasty', 'slim', 'even', 'marshy', 'semisoft', 'watery', 'safe', 'narrow-mouthed', 'soggy', 'besprent', 'winged', 'unctuous', 'narrowing', 'flyblown', 'niggardly', 'unswept', 'beautiful', 'fugly', 'unable', 'mushy', 'rangy', 'warm', 'defiantnoncompliant', 'acidulent', 'express', 'short', 'incompetent', 'stuporous', 'disfigured', 'sombre', 'familiar', 'blase', 'dinky', 'colourless', 'indigent', 'fast-breaking', 'compressible', 'squashy', 'raw', 'unlovely', 'languid', 'kinky', 'snotty', 'false', 'inefficient', 'heavyhearted', 'prompt', 'foreign', 'closefisted', 'insensible', 'reluctant', 'salving', 'micro', 'acid', 'lean', 'dull', 'elderly', 'doleful', 'ignorant', 'fresh', 'meteoric', 'bittie', 'slender', 'showery', 'demanding', 'gnomish', 'senile', 'foul', 'hardfisted', 'bittersweet', 'level', 'wisplike', 'unknown', 'aberrant', 'old', 'uninjured', 'short-dated', 'stocky', 'stingy', 'unequal', 'little', 'windy', 'etiolate', 'expensive', 'littler', 'frigid', 'aware', 'suntanned', 'strange', 'chilly', 'supernormal', 'sour', 'unwilling', 'selfish', 'empty-handed', 'oleaginous', 'weedy', 'distressing', 'squat', 'hoary', 'befouled', 'taxing', 'wide', 'haggard', 'indefinable', 'prosaic', 'softish', 'reedy', 'pint-sized', 'tallish', 'acidulous', 'spare', 'buttery', 'hypocritical', 'tiny', 'white', 'unusual', 'mad', 'bitty', 'dissimulative', 'scrofulous', 'shrivelled', 'normal', 'scarecrowish', 'nonflavoured', 'experienced', 'poverty-stricken', 'forthcoming', 'unclear', 'sexagenarian', 'narrow', 'unvoluntary', 'tall-growing', 'washy', 'muggy', 'pale', 'smutty', 'unergetic', 'flossy', 'vinegarish', 'pricey', 'penny-pinching', 'tacky', 'unacquainted', 'uncoordinated', 'undersized', 'moneyless', 'antidromic', 'noisy', 'washed', 'decisive', 'scurrying', 'unhurt', 'tanned', 'chintzy', 'overage', 'clipped', 'solidified', 'loose', 'snub', 'teentsy', 'grey', 'wooly', 'itty-bitty', 'slight', 'fouled', 'plundered', 'sane', 'challenging', 'squalid', 'ratty', 'squabby', 'stone-broke', 'pricy', 'dirty', 'flaccid', 'drippy', 'ill-favored', 'lilliputian', 'acidic', 'impecunious', 'sociable', 'doddery', 'wispy', 'tapering', 'stumpy', 'filthy', 'unsuspecting', 'casual', 'unreal', 'unwitting', 'waxy', 'skinny', 'wasp-waisted', 'gray-haired', 'bleached', 'willing', 'tangy', 'lamentable', 'degage', 'squeezable', 'stony-broke', 'cushiony', 'emeritus', 'organized', 'dazed', 'bedraggled', 'concerned', 'half-baked', 'velvet', 'mucky', 'natural', 'counterfeit', 'spongelike', 'unformed', 'high-velocity', 'wet', 'lemony', 'stubby', 'weensy', 'pocketable', 'deviant', 'flyaway', 'distant', 'unconcerned', 'faded', 'invulnerable', 'miry', 'short-term', 'broke', 'savourless', 'tapered', 'age', 'gray-headed', 'hideous', 'undried', 'unorganized', 'unaware', 'deplorable', 'difficult', 'squab', 'gaunt', 'unsightly', 'short_and_sweet', 'informal', 'glassy', 'cottony', 'swift', 'competent', 'smarmy', 'spindle-shanked', 'white-haired', 'minuscule', 'short-range', 'sycophantic', 'truncated', 'fleeting', 'grizzly', 'gilded', 'petite', 'midget', 'undefinable', 'valuable', 'congealed', 'vacant', 'scrimy', 'black', 'dumpy', 'soporiferous', 'large', 'bland', 'nutcase', 'poor', 'uncommunicative', 'shrunken', 'disingenuous', 'beggarly', 'sloughy', 'ungenerous', 'extravert', 'sourish', 'glazed', 'statuesque', 'underweight', 'common', 'sorry', 'unnatural', 'silent', 'costly', 'lesser', 'trim', 'incapable', 'waxen', 'dirty-faced', 'pocket-sized', 'shortish', 'meagerly', 'flyspeck', 'octogenarian', 'small', 'insipid', 'loath', 'reedlike', 'dishonorable', 'loony', 'wizened', 'accelerated', 'boney', 'averse', 'wasted', 'anile', 'high-ticket', 'concrete', 'wearisome', 'demulcent', 'void', 'unstructured', 'artful', 'inconclusive', 'dangerous', 'generous', 'ransacked', 'listless', 'sincere', 'parsimonious', 'svelte', 'dishonest', 'shrimpy', 'fail-safe', 'overaged', 'unflavoured', 'teeny', 'abbreviated', 'sooty', 'deviate', 'over-the-hill', 'short-snouted', 'brunette', 'remote', 'meanspirited', 'downlike', 'cooked', 'removed', 'subnormal', 'leggy', 'smallish', 'anomalous', 'gray', 'flavourless', 'straplike', 'riskless', 'subatomic', 'perverted', 'happy', 'telescoped', 'pillaged', 'dewy', 'secure', 'ugly', 'constrictive', 'fast', 'brunet', 'aging', 'displeasing', 'complicated', 'cobwebby', 'dumb', 'freakish', 'draggled', 'tragicomical', 'nonflavored', 'doddering', 'greasy', 'tart', 'minute', 'young', 'oldish', 'unprovided', 'withered', 'solid-state', 'lifeless', 'fat', 'scarce', 'far', 'plausible', 'miniscule', 'brachydactylic', 'logy', 'spindly', 'vague', 'sunken-eyed', 'half-size', 'height', 'safe-and-sound', 'cool', 'unmindful', 'dry', 'skint', 'high-speed', 'uncleanly', 'sweet', 'sordid', 'travel-soiled', 'unincorporated', 'abundant', 'hesitant', 'solid', 'hesitating', 'irregular', 'vapid', 'risk-free', 'deficient', 'grotesque', 'ho-hum', 'unwishful', 'stately', 'bantam', 'bootlicking', 'senescent', 'microscopic', 'soporific', 'miserly', 'short-run', 'rich', 'coagulated', 'oblivious', 'insufficient', 'blank', 'quick', 'humid', 'fulsome', 'cheap', 'hurrying', 'smaller', 'bust', 'dank', 'cheeseparing', 'feigned', 'melancholic', 'crazy', 'needy', 'penniless', 'disinclined', 'cold', 'slim-waisted', 'tightfisted', 'dampish', 'spindle-legged', 'energetic', 'prosy', 'tasteless', 'repulsive', 'neutral', 'ageing', 'muddy', 'pinched', 'pensive', 'swampy', 'sticky', 'infrequent', 'harmless', 'unexciting', 'introvert', 'atomic', 'brief', 'low-set', 'extroverted', 'pocket-size', 'smudgy', 'lemonlike', 'unwashed', 'unskilled', 'begrimed', 'squatty', 'flocculent', 'grey-headed', 'savorless', 'heavyset', 'drizzly', 'looney', 'long-legged', 'uncharitable', 'somber', 'jelled', 'waterlogged', 'chinchy', 'overstuffed', 'astringent', 'thin', 'jellied', 'exceptional', 'indifferent', 'rapid', 'darkened', 'reeking', 'velvety', 'tedious', 'overpriced', 'untoasted', 'alacritous', 'unpicturesque', 'bony', 'jejune', 'fleecy', 'mean', 'grudging', 'unflavored', 'frosty', 'greyed', 'meager', 'straightaway', 'nonagenarian', 'fluffy', 'subacid', 'bronzed', 'awkward', 'soiled', 'long-shanked', 'softening', 'unappetising', 'teensy', 'chunky', 'shriveled', 'long', 'daunting', 'languorous', 'lousy', 'gaseous', 'loose-fitting', 'sawn-off', 'near', 'elflike', 'travel-stained', 'twiggy', 'unarticulate', 'blistering', 'vinegary', 'slender-waisted', 'big-ticket', 'stringy', 'weirdo', 'indisposed', 'experient', 'interesting', 'nasty', 'mingy', 'dreamy', 'buggy', 'tall-stalked', 'unappetizing', 'liberal', 'older', 'monstrous', 'ill-favoured', 'evil-looking', 'instantaneous', 'red-hot', 'runty', 'pint-size', 'able', 'looted', 'weeny', 'empty', 'bright', 'boring', 'maculate', 'oily', 'dearly-won', 'acerbic', 'unstimulating', 'vacuous', 'cheeselike', 'simple', 'dear', 'foggy', 'rare', 'high-priced', 'thick', 'truncate', 'whitened', 'soft', 'gaga', 'short-stalked', 'cadaverous', 'tiresome', 'dingy', 'colorless', 'wistful', 'fast-paced', 'gangling', 'uninteresting', 'unsalted', 'close', 'skeletal', 'bitter', 'outgoing', 'abnormal', 'imitative', 'misty', 'limited', 'asleep', 'anorexic', 'instant', 'elfin', 'senior', 'unclean', 'spongy', 'augean', 'blithe', 'untroubled', 'drab', 'raunchy', 'centenarian', 'shortened', 'necessitous', 'quaggy', 'melancholy', 'toadyish', 'backward', 'grey-haired', 'deep-eyed', 'half-length', 'uncooked', 'sawed-off', 'mute', 'superannuated', 'unofficial', 'anorectic', 'waxlike', 'hard_up', 'flat', 'microscopical', 'nonchalant', 'steaming', 'irresolute', 'bare', 'curtal', 'grungy', 'squishy', 'clear', 'colorful', 'momentaneous', 'lethargic', 'detached', 'grubby', 'wiry', 'tragicomic', 'puny', 'insane', 'unattractive', 'small-scale', 'extraordinary', 'earthbound', 'involuntary', 'woolly', 'baggy', 'meagre', 'immediate', 'unqualified', 'lackadaisical', 'emaciated', 'bedewed', 'mournful', 'tragical', 'feculent', 'middle-aged', 'infinitesimal', 'uneager', 'constricting', 'clammy', 'speedy', 'obsequious', 'teensy-weensy', 'irksome', 'double-quick', 'indecisive', 'wee', 'dark', 'tragic', 'narcotic', 'uninvolved', 'acetose', 'miniature', 'soapy', 'underdone', 'nonvoluntary', 'lightless', 'obscure', 'meretricious', 'uncommon', 'yielding', 'hoar', 'etiolated', 'faraway', 'insouciant', 'long-stalked', 'unseasoned', 'unhazardous', 'unpalatable', 'downy', 'steamy', 'hollow-eyed', 'olive-sized', 'sodden', 'semisolid', 'slow', 'penurious', 'unfamiliar', 'strait', 'venerable', 'dulled', 'compact', 'groggy', 'lumpy', 'extrovert', 'full', 'undersize', 'grimy', 'lank', 'destitute', 'scrimpy', 'big', 'snot-nosed', 'moist', 'aged', 'hot', 'flavorless', 'sad', 'gangly', 'lurid', 'inactive', 'diminutive', 'pitiful', 'sloppy', 'soppy', 'wizen', 'cushioned', 'ponderous', 'fugitive', 'free', 'scummy', 'fawning', 'defective', 'narrowed', 'lanky', 'rawboned', 'specious', 'thickset', 'rainy', 'mellow', 'scrawny', 'twiglike', 'emollient', 'teeny-weeny', 'acetous', 'ancient', 'acerb', 'fleet', 'hard', 'mature', 'washed-out', 'damp', 'deadening', 'vicarious', 'brachydactylous', 'brushed', 'padded', 'insincere', 'itsy-bitsy', 'putdownable', 'boggy', 'unconscious'],

        ['entry', 'north', 'northeast', 'outside', 'alive', 'degressive', 'rear', 'recollect', 'forth', 'entranceway', 'internal', 'beginning', 'descend', 'later', 'previously', 'forwards', 'inhale', 'emerge', 'anterior', 'undersurface', 'decline', 'bottom', 'outward', 'employ', 'beneath', 'afterwards', 'dynamic', 'frontward', 'backward', 'out-of-door', 'downward-arching', 'return', 'south', 'mortal', 'downwardly', 'before', 'forrard', 'rise', 'entree', 'live', 'up', 'forrad', 'backwards', 'external', 'turnabout', 'east', 'sink', 'final', 'false', 'exterior', 'decrement', 'toward', 'higher', 'unchanging', 'living', 'vacant', 'finale', 'outdoor', 'after', 'skyward', 'call_up', 'aside', 'forepart', 'risen', 'terminal', 'terminate', 'recall', 'posterior', 'call_back', 'back', 'onward', 'downwards', 'output', 'interior', 'finish', 'true', 'still', 'incorrect', 'southeast', 'retreat', 'descendent', 'input', 'under', 'mistaken', 'aweigh', 'inbound', 'away', 'frontwards', 'heavenward', 'west', 'rearward', 'lead', 'drop', 'submerge', 'underside', 'static', 'immortal', 'downward-sloping', 'beforehand', 'sack', 'downslope', 'raining', 'first', 'increment', 'upwards', 'leading', 'dormie', 'exit', 'top', 'uphill', 'down', 'displace', 'subsequently', 'entrance', 'off', 'ascendent', 'entryway', 'unmoving', 'occupied', 'fire', 'conclusion', 'sprouted', 'inside', 'last', 'dismiss', 'declivitous', 'proceed', 'retrieve', 'descendant', 'on', 'over', 'reverse', 'lift', 'climb', 'in', 'ascent', 'end', 'wrong', 'forget', 'downward', 'dead', 'ascendant', 'turnaround', 'rearwards', 'tail', 'inverse', 'reversion', 'ahead', 'ascend', 'front', 'subsequent', 'southwest', 'free', 'dive', 'pick_up', 'upbound', 'outbound', 'upfield', 'exhale', 'earlier', 'falling', 'drizzling', 'upward', 'remember', 'out', 'afterward', 'fall', 'above', 'outer', 'behind', 'ending', 'dropping', 'below', 'dormy', 'forward', 'reversal', 'downhill', 'upslope']

    ]
    

    # run(PATH_output_dir, domain, keywords)
    

    # with open(PATH_keywords_file, 'r') as f:
    #     keywords = f.readlines()

    # noun-plural_reg
    # keywords = ['gods', 'examples', 'player', 'deaths', 'office', 'ideas', 'hours', 'differences', 'colleges', 'year', 'offices', 'facts', 'roles', 'songs', 'governments', 'night', 'villages', 'road', 'friend', 'difference', 'user', 'resource', 'members', 'student', 'car', 'population', 'directors', 'customers', 'director', 'roads', 'problems', 'students', 'version', 'areas', 'products', 'website', 'week', 'street', 'users', 'things', 'solution', 'government', 'resources', 'cars', 'science', 'applications', 'months', 'streets', 'town', 'sciences', 'village', 'day', 'system', 'years', 'players', 'month', 'rivers', 'department', 'towns', 'album', 'populations', 'laws', 'thing', 'events', 'councils', 'application', 'period', 'fact', 'customer', 'problem', 'product', 'versions', 'language', 'nights', 'systems', 'law', 'websites', 'departments', 'idea', 'death', 'event', 'albums', 'developments', 'river', 'song', 'example', 'periods', 'solutions', 'role', 'college', 'development', 'god', 'council', 'days', 'friends', 'hour', 'area', 'member', 'languages', 'weeks']

    # L01 [hypernyms - animals]
    # keywords = ['pony', 'living_thing', 'vulture', 'feline', 'physical_physical_entity', 'goose', 'jaguar', 'anseriform_bird', 'archosaurian', 'eutherian_mammal', 'viper', 'gallinacean', 'duck', 'raptor', 'locomote', 'hominid', 'dog', 'animal', 'mamba', 'theropod', 'even-toed_ungulate', 'organism', 'snake', 'beaver', 'porcupine', 'physical_hymenopteron', 'beetle', 'deer', 'buffalo', 'hoofed_mammal', 'odd-toed_ungulate', 'craniate', 'dictyopterous_insect', 'orangutan', 'hawk', 'elapid', 'allosaurus', 'stegosaurus', 'physical_hoofed_mammal', 'hymenopteron', 'cockroach', 'archosaurian_reptile', 'ophidian', 'bird', 'insect', 'chimpanzee', 'eutherian', 'bird_of_prey', 'dinosaur', 'cattle', 'bison', 'tiger', 'big_cat', 'creature', 'fox', 'ruminant', 'mammal', 'ant', 'equus_caballus', 'domestic_animal', 'maniraptor', 'gibbon', 'jackal', 'bird-footed_dinosaur', 'owl', 'archosaur', 'mouse', 'bovine', 'bee', 'turkey', 'hymenopterous_insect', 'domesticated_animal', 'falcon', 'butterfly', 'lepidopteran', 'eagle', 'theropod_dinosaur', 'rodent', 'cobra', 'reptile', 'ape', 'chicken', 'poultry', 'arthropod', 'fowl', 'primate', 'cow', 'chordate', 'physical_entity', 'gorilla', 'cat', 'iving_thing', 'equine', 'quail', 'wolf', 'beast', 'artiodactyl_mammal', 'horned_dinosaur', 'artiodactyl', 'animate_being', 'carnivore', 'domestic_fowl', 'water_fowl', 'fauna', 'placental', 'perissodactyl_mammal', 'anaconda', 'wildfowl', 'hymenopteran', 'serpent', 'lion', 'horse', 'velociraptor', 'boa', 'rattlesnake', 'causal_agent', 'pit_viper', 'gnawer', 'ungulate', 'mammalian', 'perissodactyl', 'tyrannosaurus', 'invertebrate', 'chinchilla', 'triceratops', 'lepidopteron', 'wild_fowl', 'ceratopsian', 'canid', 'bovid', 'coyote', 'human', 'felid', 'raptorial_bird', 'armored_dinosaur', 'squirrel', 'leopard', 'placental_mammal', 'waterfowl', 'equid', 'vertebrate', 'gallinaceous_bird', 'lepidopterous_insect', 'elapid_snake', 'canine', 'hymenopter', 'goat', 'being']
    
    # /3_Encyclopedic_semantics/E01 [country - capital].txt
    # keywords = ['lima', 'canada', 'turkey', 'stockholm', 'chile', 'manila', 'switzerland', 'lisbon', 'hungary', 'france', 'china', 'dhaka', 'iran', 'helsinki', 'baghdad', 'belgrade', 'australia', 'tokyo', 'germany', 'sweden', 'lebanon', 'beirut', 'tbilisi', 'syria', 'bangkok', 'peru', 'ukraine', 'georgia', 'rome', 'damascus', 'cairo', 'indonesia', 'austria', 'pakistan', 'vienna', 'england', 'london', 'kingston', 'athens', 'ottawa', 'iraq', 'islamabad', 'warsaw', 'nigeria', 'cuba', 'romania', 'tehran', 'denmark', 'ireland', 'canberra', 'kiev', 'oslo', 'norway', 'budapest', 'dublin', 'bulgaria', 'portugal', 'santiago', 'conakry', 'finland', 'moscow', 'taipei', 'spain', 'russia', 'berlin', 'jamaica', 'bern', 'serbia', 'beijing', 'croatia', 'kabul', 'madrid', 'sofia', 'bangladesh', 'paris', 'vietnam', 'uk', 'nairobi', 'hanoi', 'bucharest', 'abuja', 'poland', 'havana', 'ankara', 'egypt', 'brussels', 'jordan', 'copenhagen', 'britain', 'kenya', 'taiwan', 'afghanistan', 'italy', 'zagreb', 'guinea', 'japan', 'thailand', 'philippines', 'greece', 'amman', 'belgium', 'jakarta']


    # # /3_Encyclopedic_semantics/E02 [country - language]
    # keywords = ['greenlandic', 'austria', 'canada', 'serbian', 'argentina', 'moldovan', 'cambodia', 'frisian', 'kuwait', 'guatemala', 'nahuatl', 'norwegian', 'philippines', 'french', 'jamaica', 'dutch', 'nicaragua', 'irish', 'mozambique', 'jordan', 'albanian', 'norway', 'palestine', 'kosovo', 'moldova', 'syria', 'chile', 'guyana', 'tagalog', 'haiti', 'morocco', 'bolivia', 'qazaq', 'greek', 'creole', 'guam', 'ecuador', 'venezuela', 'german', 'bangla', 'catalan', 'bokmål', 'bokmal', 'ethiopia', 'kazakhstan', 'egypt', 'denmark', 'brazil', 'bengali', 'arabic', 'kurdish', 'berber', 'portuguese', 'usa', 'spanish', 'peru', 'iran', 'switzerland', 'amharic', 'russian', 'fiji', 'netherlands', 'andorra', 'cuba', 'chamorro', 'english', 'filipino', 'danish', 'guadeloupe', 'cyprus', 'chinese', 'nynorsk', 'gaelic', 'bahamas', 'kazak', 'hebrew', 'israel', 'romanian', 'quechua', 'khmer', 'iraq', 'ireland', 'italian', 'taiwan', 'turkish', 'barbados', 'bangladesh', 'persian', 'faroese', 'mexico', 'colombia', 'australia', 'belize']

    # /3_Encyclopedic_semantics/E03 [UK_city - county]
    # keywords = ['norfolk', 'gwent', 'sheffield', 'winchester', 'newport', 'cambridgeshire', 'swansea', 'bath', 'yorkshire', 'cheshire', 'gloucester', 'salford', 'gloucestershire', 'canterbury', 'wells', 'aberdeen', 'bradford', 'plymouth', 'antrim', 'york', 'brighton', 'wolverhampton', 'lincolnshire', 'aberdeenshire', 'wiltshire', 'southampton', 'derby', 'portsmouth', 'highlands', 'devon', 'crawley', 'berkshire', 'liverpool', 'carlisle', 'cambridge', 'hull', 'cumbria', 'inverness', 'cardiff', 'lancaster', 'birmingham', 'northumberland', 'lowlands', 'oxfordshire', 'preston', 'worcester', 'oxford', 'midlands', 'stirlingshire', 'stirling', 'leeds', 'worcestershire', 'norwich', 'somerset', 'herefordshire', 'edinburgh', 'wakefield', 'nottingham', 'glasgow', 'lincoln', 'sussex', 'dundee', 'belfast', 'reading', 'glamorgan', 'chichester', 'kent', 'newcastle', 'manchester', 'chester', 'exeter', 'hereford', 'derbyshire', 'salisbury', 'nottinghamshire', 'hampshire', 'leicester', 'coventry', 'ely', 'lancashire']
    # keywords = ['roads']


    # keywords = ['georgian', 'soviet', 'german', 'dickens', 'raphael', 'kant', 'french', 'michelangelo', 'beethoven', 'galilei', 'strauss', 'hitler', 'caesar', 'hegel', 'corsican', 'darwin', 'polish', 'copernicus', 'aristotle', 'kepler', 'jewish', 'tolstoi', 'mozart', 'wagner', 'edison', 'greek', 'marx', 'descartes', 'fermi', 'tchaikovsky', 'locke', 'plato', 'confucius', 'einstein', 'dutch', 'american', 'hume', 'truman', 'gorbachev', 'hawking', 'napoleon', 'russian', 'depp', 'lennon', 'british', 'lavoisier', 'roman', 'lenin', 'machiavelli', 'maxwell', 'spinoza', 'lincoln', 'italian', 'dostoyevsky', 'pascal', 'stalin', 'english', 'euclid', 'mencius', 'leibniz', 'scottish', 'newton', 'jolie', 'balzac', 'chinese', 'homer', 'austrian', 'rousseau']

    # E05 [name - occupation]
    # keywords = ['designer', 'shakespeare', 'plato', 'dante', 'jolie', 'playwright', 'lincoln', 'governor', 'sculptor', 'mathematician', 'author', 'leader', 'actor', 'balzac', 'biologist', 'aristotle', 'communist', 'nazi', 'inventor', 'mozart', 'rousseau', 'moses', 'marx', 'astrologer', 'strauss', 'geologist', 'wittgenstein', 'philosopher', 'explorer', 'euler', 'producer', 'actress', 'dickens', 'filmmaker', 'columbus', 'darwin', 'spinoza', 'kant', 'michelangelo', 'humanitarian', 'locke', 'painter', 'caesar', 'engineer', 'haydn', 'statesman', 'mencius', 'astronomer', 'andersen', 'napoleon', 'descartes', 'picasso', 'confucius', 'logician', 'activist', 'kepler', 'schwarzenegger', 'newton', 'artist', 'etcher', 'writer', 'politician', 'einstein', 'dictator', 'architect', 'musician', 'physicist', 'critic', 'composer', 'psysicist', 'tolstoi', 'goethe', 'wagner', 'director', 'stalin', 'truman', 'beethoven', 'scientist', 'edison', 'prophet', 'president', 'depp', 'hitler', 'emperor', 'naturalist', 'novelist', 'hume', 'maxwell', 'rembrandt', 'pacino', 'poet', 'hegel', 'raphael', 'commander', 'hawking', 'businessman', 'pascal']

    # 3_Encyclopedic_semantics/E06 [animal - young]
    # keywords = ['cob', 'cub', 'elephant', 'camel', 'kid', 'skunk', 'farrow', 'raccoon', 'caterpillar', 'snake', 'fox', 'bear', 'whale', 'fawn', 'fly', 'buffalo', 'goldfish', 'mink', 'beetle', 'colt', 'minnmow', 'lamb', 'duck', 'whelp', 'beaver', 'salmon', 'fish', 'puppy', 'smolt', 'chimpanzee', 'kitten', 'spawn', 'stot', 'panda', 'wolf', 'maggot', 'tiger', 'nymph', 'foal', 'monkey', 'filly', 'piglet', 'cosset', 'cat', 'nestling', 'hatchling', 'badger', 'deer', 'ape', 'gorilla', 'bunny', 'lambkin', 'shark', 'herring', 'pupa', 'cicada', 'pig', 'seal', 'trout', 'ox', 'butterfly', 'cricket', 'cockroach', 'woodchuck', 'cattle', 'chrysalis', 'baby', 'infant', 'weasel', 'rabbit', 'ferret', 'lion', 'duckling', 'shoat', 'egg', 'bee', 'horse', 'sheep', 'kit', 'pup', 'larva', 'dog', 'insect', 'fry', 'goat', 'calf', 'grub', 'heifer', 'muskrat', 'fingerling']


    


    
    # domain = "gender noun"
    # run(PATH_output_dir, domain, keywords)


    for k in range(len(domains)):
        keywords = keywords_list[k]
        domain = domains[k]
        for i in keywords:
            print(i)
            run(PATH_output_dir, domain, [i])



