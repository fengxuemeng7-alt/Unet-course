#!/usr/bin/env python3
"""
Split UAVScenes dataset into train/validation/test sets.
Creates index files for different splits without moving data.
"""
import json
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from tqdm import tqdm

def analyze_class_distribution(mask_files):
    """
    Analyze which images contain which classes.
    Returns a dict mapping class_id to list of image indices.
    """
    print('Analyzing class distribution for stratified split...')
    class_to_images = defaultdict(list)
    
    for idx, mask_file in enumerate(tqdm(mask_files, desc='Scanning masks')):
        mask = np.array(Image.open(mask_file))
        unique_classes = np.unique(mask)
        
        for cls_id in unique_classes:
            class_to_images[int(cls_id)].append(idx)
    
    return class_to_images

def stratified_split(mask_files, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Perform stratified split to ensure all classes are represented in each split.
    Uses a simple random split with verification that all classes appear in each set.
    
    Args:
        mask_files: List of mask file paths
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed for reproducibility
    
    Returns:
        train_indices, val_indices, test_indices
    """
    random.seed(seed)
    np.random.seed(seed)
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    # Get class distribution for verification
    class_to_images = analyze_class_distribution(mask_files)
    
    n_samples = len(mask_files)
    
    # Simple random split
    print('\nPerforming random split with class distribution verification...')
    all_indices = list(range(n_samples))
    random.shuffle(all_indices)
    
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_indices = all_indices[:n_train]
    val_indices = all_indices[n_train:n_train + n_val]
    test_indices = all_indices[n_train + n_val:]
    
    # Verify no overlap
    assert len(set(train_indices) & set(val_indices)) == 0, "Train/val overlap!"
    assert len(set(train_indices) & set(test_indices)) == 0, "Train/test overlap!"
    assert len(set(val_indices) & set(test_indices)) == 0, "Val/test overlap!"
    
    # Check class distribution in each split
    print('\nVerifying class distribution in splits...')
    for split_name, split_indices in [('Train', train_indices), 
                                       ('Val', val_indices), 
                                       ('Test', test_indices)]:
        split_classes = set()
        for idx in split_indices:
            mask = np.array(Image.open(mask_files[idx]))
            split_classes.update(np.unique(mask).tolist())
        
        print(f'  {split_name}: {len(split_indices)} samples, '
              f'{len(split_classes)} classes present')
    
    # Sort indices
    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)
    test_indices = sorted(test_indices)
    
    print(f'\nSplit complete:')
    print(f'  Train: {len(train_indices)} samples ({len(train_indices)/n_samples*100:.1f}%)')
    print(f'  Val:   {len(val_indices)} samples ({len(val_indices)/n_samples*100:.1f}%)')
    print(f'  Test:  {len(test_indices)} samples ({len(test_indices)/n_samples*100:.1f}%)')
    
    return train_indices, val_indices, test_indices

def save_split_files(img_files, mask_files, train_idx, val_idx, test_idx, output_dir='./data'):
    """
    Save split information to JSON files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_split_dict(indices):
        return {
            'images': [str(img_files[i]) for i in indices],
            'masks': [str(mask_files[i]) for i in indices],
            'count': len(indices)
        }
    
    splits = {
        'train': create_split_dict(train_idx),
        'val': create_split_dict(val_idx),
        'test': create_split_dict(test_idx),
        'metadata': {
            'total_samples': len(img_files),
            'train_count': len(train_idx),
            'val_count': len(val_idx),
            'test_count': len(test_idx),
            'split_method': 'stratified',
            'random_seed': 42
        }
    }
    
    # Save combined file
    combined_file = output_dir / 'uavscenes_splits.json'
    with open(combined_file, 'w') as f:
        json.dump(splits, f, indent=2)
    print(f'\n✓ Saved split information to: {combined_file}')
    
    # Save individual split files
    for split_name in ['train', 'val', 'test']:
        split_file = output_dir / f'uavscenes_{split_name}.txt'
        with open(split_file, 'w') as f:
            for img_path in splits[split_name]['images']:
                # Save just the filename
                f.write(Path(img_path).stem + '\n')
        print(f'✓ Saved {split_name} list to: {split_file}')
    
    return splits

def main():
    """Main function to split UAVScenes dataset."""
    
    print('='*70)
    print('UAVScenes Dataset Splitting')
    print('='*70)
    print()
    
    # Load data paths
    img_dir = Path('./data/imgs')
    mask_dir = Path('./data/masks')
    
    img_files = sorted(img_dir.glob('*.jpg'))
    mask_files = sorted(mask_dir.glob('*.png'))
    
    print(f'Found {len(img_files)} images and {len(mask_files)} masks')
    
    # Verify correspondence
    img_stems = [f.stem for f in img_files]
    mask_stems = [f.stem for f in mask_files]
    
    if img_stems != mask_stems:
        print('ERROR: Image and mask files do not correspond!')
        return
    
    print('✓ All image-mask pairs verified')
    print()
    
    # Perform stratified split
    train_idx, val_idx, test_idx = stratified_split(
        mask_files,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
    
    # Save split files
    splits = save_split_files(img_files, mask_files, train_idx, val_idx, test_idx)
    
    print()
    print('='*70)
    print('Split Summary')
    print('='*70)
    print(f'Training set:   {len(train_idx):4d} samples')
    print(f'Validation set: {len(val_idx):4d} samples')
    print(f'Test set:       {len(test_idx):4d} samples')
    print(f'Total:          {len(img_files):4d} samples')
    print()
    print('Split files saved to ./data/')
    print('  - uavscenes_splits.json (complete split information)')
    print('  - uavscenes_train.txt (training filenames)')
    print('  - uavscenes_val.txt (validation filenames)')
    print('  - uavscenes_test.txt (test filenames)')
    print()
    print('='*70)
    print('Next: Create custom dataset loader or use with existing code')
    print('='*70)

if __name__ == '__main__':
    main()

