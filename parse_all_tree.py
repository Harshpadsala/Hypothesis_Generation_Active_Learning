import os
import csv
from parse_tree import load_tree, find_problematic_nodes, iter_nodes

# Output file names
DETAIL_FILE = "problematic_nodes.csv"
SUMMARY_FILE = "quality_report.csv"


# finds all the paths for json tree file in each subfolder of dataset
def get_tree_files(root_dir: str) -> list:
    """
    Traverse the given root directory and collect all paths
    that contain a 'tree.json' file.

    Args:
        root_dir (str): Root directory to search.

    Returns:
        list: List of full file paths to 'tree.json'.
    """
    tree_files = []

    # Walk through directory structure
    for root, _, filenames in os.walk(root_dir):
        if "tree.json" in filenames:
            tree_files.append(os.path.join(root, "tree.json"))

    return tree_files

# finds foldername (usually node name) and subfolder name(run_1 every time)
def extract_metadata(path: str) -> tuple:
    """
    Extract category and run name from file path.

    Expected structure:
        dataset/<category>/<run>/tree.json

    Args:
        path (str): Full file path.

    Returns:
        tuple: (category, run_name)
    """
    parts = path.split(os.sep)

    category = parts[-3] if len(parts) >= 3 else "unknown"
    run_name = parts[-2] if len(parts) >= 2 else "unknown"

    print("*"*50 , 'category and run name')
    print(category,run_name)

    return category, run_name

# runs pipeline 
def run():
    """
    Main pipeline to:
    1. Locate all tree.json files
    2. Analyze each tree for problematic nodes
    3. Write:
        - Detailed report (node-level issues)
        - Summary report (file-level metrics)

    Output:
        - problematic_nodes.csv
        - quality_report.csv

    Note:
        Files are opened in 'w' mode → overwritten each run.
    """

    # Step 1: Collect all tree.json files
    tree_files = get_tree_files("dataset") # list of paths for all json tree files

    print(f"Found {len(tree_files)} tree files\n")

    # Step 2: Open output files (overwrite mode)
    with open(DETAIL_FILE, "w", newline="", encoding="utf-8") as f_detail, \
         open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as f_summary:

        detail_writer = csv.writer(f_detail)
        summary_writer = csv.writer(f_summary)

        # Step 3: Write CSV headers
        detail_writer.writerow([
            "file", "category", "run",
            "node_name", "parent_name", "children",
            "depth", "path", "response"
        ])

        summary_writer.writerow([
            "file", "category", "total_nodes",
            "problematic_nodes", "percentage_problematic"
        ])

        # Step 4: Process each tree file
        for file_path in tree_files:
            try:
                # Load tree structure
                root = load_tree(file_path)

                # Count total nodes
                total_nodes = sum(1 for _ in iter_nodes(root))

                # Identify problematic nodes
                problems = find_problematic_nodes(root)
                num_problem = len(problems)

                # Calculate percentage safely
                percentage = (num_problem / total_nodes) * 100 if total_nodes > 0 else 0

                # Extract metadata from path
                category, run_name = extract_metadata(file_path)

                # Step 5: Write detailed issues (node-level)
                for p in problems:
                    detail_writer.writerow([
                        file_path,
                        category,
                        run_name,
                        p.get("node_name", ""),
                        p.get("parent_name", ""),
                        ", ".join(p.get("children", [])),
                        p.get("depth", ""),
                        p.get("path", ""),
                        p.get("response", "")
                    ])

                # Step 6: Write summary (file-level)
                summary_writer.writerow([
                    file_path,
                    category,
                    total_nodes,
                    num_problem,
                    round(percentage, 2)
                ])

                print(f"Done: {file_path} | {num_problem}/{total_nodes} ({percentage:.2f}%)")

            except Exception as e:
                # Catch errors per file so pipeline continues
                print(f"Error processing {file_path}: {e}")


if __name__ == "__main__":
    run()