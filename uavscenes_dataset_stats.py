#!/usr/bin/env python3
"""
Analyze UAVScenes dataset statistics.
Provides comprehensive information about the dataset for training preparation.
"""
import sys
sys.path.insert(0, './data')

import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import cmap
from cmap import cmap

def analyze_dataset():
    """Analyze UAVScenes dataset and generate statistics."""
    
    print('='*70)
    print('UAVScenes Dataset Statistics')
    print('='*70)
    print()
    
    # Load paths
    img_dir = Path('./data/imgs')
    mask_dir = Path('./data/masks')
    
    img_files = sorted(img_dir.glob('*.jpg'))
    mask_files = sorted(mask_dir.glob('*.png'))
    
    print(f'Dataset Overview:')
    print(f'  Total images: {len(img_files)}')
    print(f'  Total masks: {len(mask_files)}')
    print()
    
    # Analyze image properties
    print('Image Properties:')
    sample_img = Image.open(img_files[0])
    print(f'  Resolution: {sample_img.size[0]}x{sample_img.size[1]} (W×H)')
    print(f'  Mode: {sample_img.mode}')
    print(f'  Format: {sample_img.format}')
    print()
    
    # Analyze class distribution
    print('Analyzing class distribution across all masks...')
    class_counts = Counter()
    class_pixel_counts = Counter()
    
    for mask_file in tqdm(mask_files, desc='Processing masks'):
        mask = np.array(Image.open(mask_file))
        unique_classes = np.unique(mask)
        
        # Count occurrences
        for cls in unique_classes:
            class_counts[int(cls)] += 1
            class_pixel_counts[int(cls)] += np.sum(mask == cls)
    
    print()
    print('='*70)
    print('Class Distribution Analysis')
    print('='*70)
    print()
    
    # Sort by class ID
    sorted_classes = sorted(class_counts.keys())
    
    print(f'{"ID":<4} {"Name":<25} {"Images":<10} {"Pixels":<15} {"Percentage":<10}')
    print('-'*70)
    
    total_pixels = sum(class_pixel_counts.values())
    
    for cls_id in sorted_classes:
        cls_name = cmap.get(cls_id, {}).get('name', 'unknown')
        if cls_name == '':
            cls_name = f'class_{cls_id}'
        
        img_count = class_counts[cls_id]
        pixel_count = class_pixel_counts[cls_id]
        percentage = (pixel_count / total_pixels) * 100
        
        print(f'{cls_id:<4} {cls_name:<25} {img_count:<10} {pixel_count:<15,} {percentage:>9.3f}%')
    
    print()
    print(f'Total classes present: {len(sorted_classes)}')
    print(f'Total classes defined in cmap: {len(cmap)}')
    
    # Find missing classes
    all_class_ids = set(cmap.keys())
    present_class_ids = set(sorted_classes)
    missing_classes = all_class_ids - present_class_ids
    
    if missing_classes:
        print(f'\nClasses defined but not present in dataset: {sorted(missing_classes)}')
        print('Note: These classes have no samples in this dataset split.')
    
    print()
    print('='*70)
    print('Dataset Summary')
    print('='*70)
    print(f'Total samples: {len(img_files)}')
    print(f'Image resolution: {sample_img.size[0]}x{sample_img.size[1]}')
    print(f'Number of classes: {len(cmap)} (defined), {len(sorted_classes)} (present)')
    print(f'Total pixels analyzed: {total_pixels:,}')
    
    # Calculate class imbalance
    max_pixels = max(class_pixel_counts.values())
    min_pixels = min(class_pixel_counts.values())
    imbalance_ratio = max_pixels / min_pixels
    
    print(f'\nClass imbalance ratio: {imbalance_ratio:.2f}:1')
    print(f'  Most common class: {max(class_pixel_counts, key=class_pixel_counts.get)} '
          f'({cmap.get(max(class_pixel_counts, key=class_pixel_counts.get), {}).get("name", "unknown")})')
    print(f'  Least common class: {min(class_pixel_counts, key=class_pixel_counts.get)} '
          f'({cmap.get(min(class_pixel_counts, key=class_pixel_counts.get), {}).get("name", "unknown")})')
    
    # Create visualization
    print('\nGenerating class distribution visualization...')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Number of images per class
    class_names = [cmap.get(cls_id, {}).get('name', f'class_{cls_id}') or f'class_{cls_id}' 
                   for cls_id in sorted_classes]
    img_counts = [class_counts[cls_id] for cls_id in sorted_classes]
    
    ax1.barh(class_names, img_counts, color='skyblue')
    ax1.set_xlabel('Number of Images')
    ax1.set_title('Images per Class')
    ax1.grid(axis='x', alpha=0.3)
    
    # Plot 2: Pixel percentage per class
    percentages = [(class_pixel_counts[cls_id] / total_pixels) * 100 
                   for cls_id in sorted_classes]
    
    ax2.barh(class_names, percentages, color='coral')
    ax2.set_xlabel('Percentage of Total Pixels (%)')
    ax2.set_title('Pixel Distribution per Class')
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    output_path = 'uavscenes_class_distribution.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'✓ Visualization saved to: {output_path}')
    
    print()
    print('='*70)
    print('Recommended Training Configuration:')
    print('='*70)
    print(f'--classes 26  # Total classes in UAVScenes')
    print(f'--batch-size 2  # For 2448x2048 images on CPU')
    print(f'--scale 0.25  # Recommended: resize to 612x512 to save memory')
    print(f'--learning-rate 0.0001')
    print(f'--validation 20  # 20% for validation')
    
    if imbalance_ratio > 10:
        print(f'\n⚠ Warning: High class imbalance detected ({imbalance_ratio:.2f}:1)')
        print('  Consider using weighted loss or focal loss')
    
    print()
    print('='*70)
    
    return {
        'num_samples': len(img_files),
        'num_classes_defined': len(cmap),
        'num_classes_present': len(sorted_classes),
        'class_distribution': dict(class_pixel_counts),
        'imbalance_ratio': imbalance_ratio
    }

if __name__ == '__main__':
    try:
        stats = analyze_dataset()
        print('Analysis complete!')
    except Exception as e:
        print(f'\nError during analysis: {e}')
        import traceback
        traceback.print_exc()

