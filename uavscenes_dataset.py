#!/usr/bin/env python3
"""
Custom Dataset class for UAVScenes data.
Extends BasicDataset with UAVScenes-specific functionality.
"""
import sys
sys.path.insert(0, './data')

import logging
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import json

from cmap import cmap

class UAVScenesDataset(Dataset):
    """
    Dataset class for UAVScenes aerial imagery segmentation.
    
    Features:
    - Handles large 2448x2048 images with downscaling
    - Supports split-based loading (train/val/test)
    - Handles class imbalance with proper mask values
    - Compatible with existing UNet training pipeline
    """
    
    def __init__(self, 
                 split='train',
                 scale=0.5, 
                 data_dir='./data',
                 use_split_file=True):
        """
        Initialize UAVScenes dataset.
        
        Args:
            split: 'train', 'val', or 'test'
            scale: Image downscaling factor (0-1)
            data_dir: Root directory containing data
            use_split_file: Whether to use split files or load all data
        """
        self.split = split
        self.scale = scale
        self.data_dir = Path(data_dir)
        
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        
        # Load image list based on split
        if use_split_file:
            self.ids = self._load_split_file(split)
            logging.info(f'Loaded {len(self.ids)} samples from {split} split')
        else:
            # Load all data
            img_dir = self.data_dir / 'imgs'
            self.ids = [f.stem for f in sorted(img_dir.glob('*.jpg'))]
            logging.info(f'Loaded all {len(self.ids)} samples (no split file used)')
        
        if not self.ids:
            raise RuntimeError(f'No samples found for split: {split}')
        
        # Define mask values (class IDs that exist in this dataset)
        # Based on analysis: [0, 1, 2, 4, 11, 13, 14, 20]
        self.mask_values = list(range(26))  # All possible classes (0-25)
        
        # Get class information from cmap
        self.class_names = {k: v['name'] or f'class_{k}' 
                           for k, v in cmap.items()}
        
        logging.info(f'Dataset initialized with {len(self.ids)} samples')
        logging.info(f'Scale factor: {scale}')
        logging.info(f'Number of classes: {len(self.mask_values)}')
    
    def _load_split_file(self, split):
        """Load sample IDs from split file."""
        split_file = self.data_dir / f'uavscenes_{split}.txt'
        
        if not split_file.exists():
            logging.warning(f'Split file not found: {split_file}')
            logging.warning('Falling back to loading all data')
            img_dir = self.data_dir / 'imgs'
            return [f.stem for f in sorted(img_dir.glob('*.jpg'))]
        
        with open(split_file, 'r') as f:
            ids = [line.strip() for line in f if line.strip()]
        
        return ids
    
    def __len__(self):
        return len(self.ids)
    
    @staticmethod
    def preprocess(pil_img, scale, is_mask):
        """
        Preprocess image or mask.
        
        Args:
            pil_img: PIL Image
            scale: Downscaling factor
            is_mask: Whether this is a mask (uses nearest neighbor) or image
        
        Returns:
            Preprocessed numpy array
        """
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        
        pil_img = pil_img.resize((newW, newH), 
                                 resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img = np.asarray(pil_img)
        
        if is_mask:
            # Mask: keep as is (class IDs)
            return img
        else:
            # Image: normalize to [0, 1]
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            else:
                img = img.transpose((2, 0, 1))  # HWC to CHW
            
            if (img > 1).any():
                img = img / 255.0
            
            return img
    
    def __getitem__(self, idx):
        """Get a sample (image, mask) pair."""
        name = self.ids[idx]
        
        # Load image and mask
        img_file = self.data_dir / 'imgs' / f'{name}.jpg'
        mask_file = self.data_dir / 'masks' / f'{name}.png'
        
        # Check files exist
        if not img_file.exists():
            raise FileNotFoundError(f'Image not found: {img_file}')
        if not mask_file.exists():
            raise FileNotFoundError(f'Mask not found: {mask_file}')
        
        # Load and preprocess
        img = Image.open(img_file)
        mask = Image.open(mask_file)
        
        assert img.size == mask.size, \
            f'Image and mask {name} should be same size, but are {img.size} and {mask.size}'
        
        img = self.preprocess(img, self.scale, is_mask=False)
        mask = self.preprocess(mask, self.scale, is_mask=True)
        
        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }


def get_uavscenes_dataloaders(batch_size=2, 
                              scale=0.5, 
                              num_workers=4,
                              data_dir='./data'):
    """
    Create train and validation dataloaders for UAVScenes.
    
    Args:
        batch_size: Batch size for training
        scale: Image downscaling factor
        num_workers: Number of worker processes for data loading
        data_dir: Root directory containing data
    
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    
    # Create datasets
    train_dataset = UAVScenesDataset(split='train', scale=scale, data_dir=data_dir)
    val_dataset = UAVScenesDataset(split='val', scale=scale, data_dir=data_dir)
    
    # Create dataloaders
    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=True, **loader_args)
    
    logging.info(f'Created dataloaders:')
    logging.info(f'  Train: {len(train_dataset)} samples, {len(train_loader)} batches')
    logging.info(f'  Val: {len(val_dataset)} samples, {len(val_loader)} batches')
    
    return train_loader, val_loader


if __name__ == '__main__':
    """Test the dataset loader."""
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print('='*70)
    print('Testing UAVScenesDataset')
    print('='*70)
    
    # Test train dataset
    print('\n1. Testing train dataset...')
    train_ds = UAVScenesDataset(split='train', scale=0.25)
    print(f'   Train samples: {len(train_ds)}')
    
    # Get a sample
    sample = train_ds[0]
    print(f'   Sample image shape: {sample["image"].shape}')
    print(f'   Sample mask shape: {sample["mask"].shape}')
    print(f'   Unique classes in mask: {torch.unique(sample["mask"]).tolist()}')
    
    # Test val dataset
    print('\n2. Testing validation dataset...')
    val_ds = UAVScenesDataset(split='val', scale=0.25)
    print(f'   Val samples: {len(val_ds)}')
    
    # Test dataloaders
    print('\n3. Testing dataloaders...')
    train_loader, val_loader = get_uavscenes_dataloaders(
        batch_size=2, 
        scale=0.25, 
        num_workers=2
    )
    
    # Get a batch
    batch = next(iter(train_loader))
    print(f'   Batch image shape: {batch["image"].shape}')
    print(f'   Batch mask shape: {batch["mask"].shape}')
    
    print('\n✓ All tests passed!')
    print('='*70)

