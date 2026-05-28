#!/usr/bin/env python3
"""
AMIA Challenge 2026 - Exploratory Data Analysis Script
Converts Jupyter notebook to executable Python script with image output to files
"""

import random
import time
import os
import torch
import torchvision
import numpy as np
import io
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.patches as patches
import shutil
import argparse


def setup_paths(base_dir=None, output_dir=None):
    """Setup data and output directories"""
    if base_dir is None:
        # Try Kaggle path first, fall back to local
        base_dir = Path("/kaggle/input/competitions/amia-public-challenge-2026")
        if not base_dir.exists():
            # Assume data is downloaded locally
            base_dir = Path("./data")
    else:
        base_dir = Path(base_dir)
    
    if output_dir is None:
        output_dir = Path("./output")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return base_dir, output_dir


def load_data(base_dir):
    """Load all competition data"""
    print("Loading data...")
    TRAIN_DIR = Path(base_dir / 'train' / 'train')
    TEST_DIR = Path(base_dir / 'test' / 'test')
    
    train_df = pd.read_csv(base_dir / "train.csv")
    test_df = pd.read_csv(base_dir / "test.csv")
    img_size = pd.read_csv(base_dir / "img_size.csv")
    sample_sub = pd.read_csv(base_dir / "sample_submission.csv")
    
    print(f"Train data: {len(train_df)} rows")
    print(f"Test data: {len(test_df)} rows")
    
    return train_df, test_df, img_size, sample_sub, TRAIN_DIR, TEST_DIR


def scale_bounding_boxes(train_df, img_size, image_size=256):
    """Scale bounding boxes to target image size"""
    print("Scaling bounding boxes...")
    
    # Merge with image size dataset
    train_df = train_df.merge(img_size, on='image_id', how='left')
    
    # dim0 = height, dim1 = width
    train_df['x_min_scaled'] = (train_df['x_min'] / train_df['dim1']) * image_size
    train_df['x_max_scaled'] = (train_df['x_max'] / train_df['dim1']) * image_size
    train_df['y_min_scaled'] = (train_df['y_min'] / train_df['dim0']) * image_size
    train_df['y_max_scaled'] = (train_df['y_max'] / train_df['dim0']) * image_size
    
    return train_df


def organize_training_images(train_df, base_dir, output_dir):
    """Organize training images into subdirectories by class"""
    print("Organizing training images by class...")
    
    new_train_dir = output_dir / 'train'
    
    # Clean up if exists
    if new_train_dir.exists():
        shutil.rmtree(new_train_dir)
    
    for idx, (_, row) in enumerate(tqdm(train_df.iterrows(), total=len(train_df))):
        image_id = row['image_id']
        class_name = row['class_name']
        
        class_dir = new_train_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        for ext in ['.jpg', '.jpeg', '.png']:
            src = base_dir / 'train' / 'train' / f'{image_id}{ext}'
            if src.exists():
                dst = class_dir / f'{image_id}{ext}'
                if not dst.exists():
                    shutil.copy2(src, dst)
                break
    
    print(f"Organized images in: {new_train_dir}")
    return new_train_dir


def load_datasets(train_dir, image_size=256, batch_size=32, validation_frac=0.2, seed=123):
    """Load and prepare datasets"""
    print("Loading datasets...")
    
    # Get pretrained transforms
    pretrained_weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    data_transforms = pretrained_weights.transforms(crop_size=image_size)
    
    # Load dataset
    full_dataset = datasets.ImageFolder(
        root=train_dir,
        transform=data_transforms
    )
    
    class_names = full_dataset.classes
    
    # Split into train and validation
    val_size = int(validation_frac * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(seed)
    )
    
    # Create dataloaders
    num_workers = os.cpu_count() // 2 if os.cpu_count() else 0
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Total samples: {len(full_dataset)}")
    print(f"Classes: {class_names}")
    
    return train_dataloader, val_dataloader, class_names, data_transforms, train_dataset


def denormalize_image(inp, data_transforms):
    """Denormalize tensor image for display"""
    inp = inp.numpy().transpose((1, 2, 0))  # C x H x W to H x W x C
    mean = data_transforms.mean
    std = data_transforms.std
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    return inp


def visualize_training_samples(train_dataloader, train_dataset, train_df, class_names, 
                               data_transforms, output_dir, batch_size=9, image_size=256):
    """Visualize training samples with bounding boxes and save to file"""
    print("Generating training samples visualization...")
    
    # Get a batch
    inputs, classes = next(iter(train_dataloader))
    
    # Get file paths for this batch
    batch_indices = train_dataloader.dataset.indices[:batch_size]
    batch_samples = [train_dataset.dataset.samples[i] for i in batch_indices if i < len(train_dataset.dataset.samples)]
    
    # Create figure
    fig, axs = plt.subplots(3, 3, figsize=(12, 12))
    axs = axs.flatten()
    
    for i, ax in enumerate(axs):
        if i < len(inputs):
            # Get image_id from file path
            if i < len(batch_samples):
                filepath = batch_samples[i][0]
                image_id = Path(filepath).stem
            else:
                image_id = f"sample_{i}"
            
            # Show image
            img_array = denormalize_image(inputs[i].cpu(), data_transforms)
            ax.imshow(img_array)
            ax.set_title(class_names[classes[i]], fontsize=10)
            ax.axis('off')
            
            # Look up and draw bounding box
            row = train_df[train_df['image_id'] == image_id]
            if not row.empty and class_names[classes[i]] != 'No finding':
                try:
                    x_min = row['x_min_scaled'].values[0]
                    y_min = row['y_min_scaled'].values[0]
                    x_max = row['x_max_scaled'].values[0]
                    y_max = row['y_max_scaled'].values[0]
                    
                    width = x_max - x_min
                    height = y_max - y_min
                    rect = patches.Rectangle(
                        (x_min, y_min), width, height,
                        linewidth=2, edgecolor='red', facecolor='none'
                    )
                    ax.add_patch(rect)
                except Exception as e:
                    print(f"Warning: Could not draw bounding box for {image_id}: {e}")
    
    plt.tight_layout()
    
    # Save figure
    output_path = output_dir / 'training_samples_with_boxes.png'
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def visualize_class_distribution(train_df, output_dir):
    """Visualize class distribution and save to file"""
    print("Generating class distribution plot...")
    
    class_counts = train_df['class_name'].value_counts()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    class_counts.plot(kind='barh', ax=ax)
    ax.set_xlabel('Count')
    ax.set_title('Distribution of Abnormality Classes')
    plt.tight_layout()
    
    output_path = output_dir / 'class_distribution.png'
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    # Also save as CSV
    csv_path = output_dir / 'class_distribution.csv'
    class_counts.to_csv(csv_path)
    print(f"Saved: {csv_path}")


def save_data_summary(train_df, test_df, class_names, output_dir):
    """Save data summary to file"""
    print("Saving data summary...")
    
    summary_path = output_dir / 'data_summary.txt'
    
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("AMIA Challenge 2026 - Data Summary\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Training samples: {len(train_df)}\n")
        f.write(f"Test samples: {len(test_df)}\n")
        f.write(f"Total classes: {len(class_names)}\n")
        f.write(f"Classes: {', '.join(class_names)}\n\n")
        
        f.write("Class Distribution:\n")
        f.write("-" * 60 + "\n")
        class_dist = train_df['class_name'].value_counts()
        for class_name, count in class_dist.items():
            percentage = (count / len(train_df)) * 100
            f.write(f"{class_name:30s}: {count:5d} ({percentage:6.2f}%)\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"Saved: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description='AMIA Challenge 2026 - EDA Script'
    )
    parser.add_argument(
        '--data-dir', 
        type=str, 
        default=None,
        help='Path to competition data directory (default: ./data or /kaggle/input/competitions/amia-public-challenge-2026)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./output',
        help='Path to output directory (default: ./output)'
    )
    parser.add_argument(
        '--image-size',
        type=int,
        default=256,
        help='Target image size (default: 256)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size (default: 32)'
    )
    parser.add_argument(
        '--skip-organize',
        action='store_true',
        help='Skip organizing training images (if already organized)'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("AMIA Challenge 2026 - Exploratory Data Analysis")
    print("=" * 60)
    
    # Setup paths
    base_dir, output_dir = setup_paths(args.data_dir, args.output_dir)
    print(f"Data directory: {base_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Load data
    train_df, test_df, img_size, sample_sub, train_dir, test_dir = load_data(base_dir)
    
    # Scale bounding boxes
    train_df = scale_bounding_boxes(train_df, img_size, args.image_size)
    
    # Organize images
    if not args.skip_organize:
        organized_train_dir = organize_training_images(train_df, base_dir, output_dir)
    else:
        organized_train_dir = output_dir / 'train'
    
    # Load datasets
    train_dataloader, val_dataloader, class_names, data_transforms, train_dataset = load_datasets(
        organized_train_dir,
        image_size=args.image_size,
        batch_size=args.batch_size
    )
    
    # Generate visualizations
    visualize_training_samples(
        train_dataloader, train_dataset, train_df, class_names, 
        data_transforms, output_dir, batch_size=9, image_size=args.image_size
    )
    
    visualize_class_distribution(train_df, output_dir)
    
    # Save summary
    save_data_summary(train_df, test_df, class_names, output_dir)
    
    print("\n" + "=" * 60)
    print("EDA Complete! Check output directory for results.")
    print("=" * 60)


if __name__ == '__main__':
    main()
