import os
import shutil
import random
import argparse

def split_dataset(dataset_dir, output_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    # Verify ratios sum to 1
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5:
        print("Error: Ratios must sum to 1")
        return

    # Define categories
    categories = ['Cataract', 'Normal']
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        for category in categories:
            os.makedirs(os.path.join(output_dir, split, category), exist_ok=True)

    print(f"Splitting dataset from {dataset_dir} to {output_dir}...")

    for category in categories:
        source_category_dir = os.path.join(dataset_dir, category)
        
        if not os.path.exists(source_category_dir):
            print(f"Warning: Directory {source_category_dir} does not exist. Skipping.")
            continue
            
        # Recursively find all files
        files = []
        for root, _, filenames in os.walk(source_category_dir):
            for filename in filenames:
                files.append(os.path.relpath(os.path.join(root, filename), source_category_dir))
        
        random.shuffle(files)
        
        total_files = len(files)
        if total_files == 0:
             print(f"Warning: No files found in {source_category_dir}")
             continue

        train_count = int(total_files * train_ratio)
        val_count = int(total_files * val_ratio)
        # Remaining goes to test to ensure we don't miss any due to rounding
        test_count = total_files - train_count - val_count
        
        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]
        test_files = files[train_count + val_count:]
        
        print(f"Processing {category}: {total_files} images (Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)})")
        
        # Function to copy files
        def copy_files(file_list, destination_split):
            for filename in file_list:
                src_path = os.path.join(source_category_dir, filename)
                # Keep only the basename for the destination to flatten structure
                dst_path = os.path.join(output_dir, destination_split, category, os.path.basename(filename))
                try:
                    shutil.copy2(src_path, dst_path)
                except Exception as e:
                    print(f"Error copying {src_path}: {e}")

        copy_files(train_files, 'train')
        copy_files(val_files, 'val')
        copy_files(test_files, 'test')

    print("Dataset splitting completed successfully.")

if __name__ == "__main__":
    # You can change these paths as needed, or pass them as arguments if you extend the script
    # For now, assuming the 'dataset' folder is in the same directory as this script
    # and we want to create 'split_dataset' folder for the output.
    
    # Default assumptions based on user request
    # User said "path of dataset folder", so let's allow input or hardcode for now for easy usage.
    
    # Using argparse for flexibility, but also providing defaults
    parser = argparse.ArgumentParser(description="Split dataset into train, val, and test.")
    parser.add_argument("--dataset_path", type=str, help="Path to the input dataset folder containing 'cataract' and 'normal'", default="dataset")
    parser.add_argument("--output_path", type=str, help="Path to the output folder", default="dataset_split")
    
    args = parser.parse_args()
    
    # If the default 'dataset' folder doesn't exist and no arg provided, maybe prompt or just warn?
    # We will just run with what we have.
    
    if not os.path.exists(args.dataset_path):
        print(f"Directory '{args.dataset_path}' not found. Please provide the correct path using --dataset_path or edit the script default.")
    else:
        split_dataset(args.dataset_path, args.output_path)
