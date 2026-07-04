#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Download jellyfish-types dataset from Kaggle and prepare it.

Prerequisites:
  1. Install kaggle: pip install kaggle
  2. Setup kaggle API: https://github.com/Kaggle/kaggle-api#api-credentials
     Download kaggle.json from Account Settings and place in ~/.kaggle/

Usage:
  python download_jellyfish_dataset.py
"""
import os
import subprocess
import shutil

def download_kaggle_dataset():
    """Download jellyfish-types dataset from Kaggle."""
    dataset_name = "anshtanwar/jellyfish-types"
    output_dir = "./data/raw"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading {dataset_name} from Kaggle...")
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_name,
        "-p", output_dir,
        "--unzip"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"Dataset downloaded and extracted to {output_dir}")
        return output_dir
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e}")
        print("Make sure you have:")
        print("  1. Installed kaggle: pip install kaggle")
        print("  2. Setup API credentials: https://github.com/Kaggle/kaggle-api#api-credentials")
        return None

def verify_dataset_structure(data_dir):
    """Verify that dataset has correct structure."""
    jellyfish_dir = os.path.join(data_dir, "jellyfish")
    
    if not os.path.exists(jellyfish_dir):
        print(f"Warning: Expected directory 'jellyfish' not found in {data_dir}")
        # Try to find the correct directory
        for item in os.listdir(data_dir):
            item_path = os.path.join(data_dir, item)
            if os.path.isdir(item_path):
                jellyfish_dir = item_path
                print(f"Using directory: {jellyfish_dir}")
                break
    
    # Count classes and images
    if os.path.exists(jellyfish_dir):
        classes = [d for d in os.listdir(jellyfish_dir) 
                  if os.path.isdir(os.path.join(jellyfish_dir, d))]
        total_images = 0
        
        print(f"\nDataset structure:")
        print(f"Classes: {len(classes)}")
        
        for cls in sorted(classes):
            cls_dir = os.path.join(jellyfish_dir, cls)
            num_images = len([f for f in os.listdir(cls_dir) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            total_images += num_images
            print(f"  {cls}: {num_images} images")
        
        print(f"Total images: {total_images}")
        return jellyfish_dir
    
    return None

def main():
    print("=" * 60)
    print("Jellyfish Dataset Preparation")
    print("=" * 60)
    
    # Download dataset
    output_dir = download_kaggle_dataset()
    
    if output_dir:
        # Verify structure
        dataset_dir = verify_dataset_structure(output_dir)
        
        if dataset_dir:
            print(f"\n✓ Dataset ready at: {dataset_dir}")
            print(f"\nUpdate your code to use:")
            print(f'  data_dir = "{dataset_dir}"')
            print(f'  dataset = ImageFolder(data_dir, transform=transform)')
            return True
    
    return False

if __name__ == "__main__":
    main()
