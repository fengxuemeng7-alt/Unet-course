#!/usr/bin/env python3
"""
Prepare UAVScenes dataset for UNet training.
Creates symbolic links to organize data without duplicating files.
"""
import os
from pathlib import Path
import shutil

def prepare_uavscenes_data():
    """
    Organize UAVScenes data into UNet's expected directory structure.
    Creates symbolic links to save disk space.
    """
    # Define paths
    img_source = Path('./data/interval5_HKisland_GNSS01_img/interval5_CAM')
    label_source = Path('./data/interval5_HKisland_GNSS01_label/interval5_CAM_label_id')
    
    img_dest = Path('./data/imgs')
    mask_dest = Path('./data/masks')
    
    # Create destination directories
    img_dest.mkdir(parents=True, exist_ok=True)
    mask_dest.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    img_files = sorted(img_source.glob('*.jpg'))
    print(f'Found {len(img_files)} images in {img_source}')
    
    # Create symbolic links for images
    print('\nCreating symbolic links for images...')
    linked_imgs = 0
    for img_file in img_files:
        dest_link = img_dest / img_file.name
        if not dest_link.exists():
            os.symlink(img_file.absolute(), dest_link)
            linked_imgs += 1
    
    print(f'Created {linked_imgs} image links')
    
    # Create symbolic links for masks
    print('\nCreating symbolic links for masks...')
    linked_masks = 0
    for img_file in img_files:
        # Corresponding mask file (same name but .png extension)
        mask_file = label_source / (img_file.stem + '.png')
        
        if mask_file.exists():
            dest_link = mask_dest / mask_file.name
            if not dest_link.exists():
                os.symlink(mask_file.absolute(), dest_link)
                linked_masks += 1
        else:
            print(f'Warning: No mask found for {img_file.name}')
    
    print(f'Created {linked_masks} mask links')
    
    # Verify data
    print('\n' + '='*60)
    print('Data organization complete!')
    print('='*60)
    print(f'Images directory: {img_dest.absolute()}')
    print(f'  Total files: {len(list(img_dest.glob("*")))}')
    print(f'\nMasks directory: {mask_dest.absolute()}')
    print(f'  Total files: {len(list(mask_dest.glob("*")))}')
    
    # Check for mismatches
    img_stems = {f.stem for f in img_dest.glob('*.jpg')}
    mask_stems = {f.stem for f in mask_dest.glob('*.png')}
    
    if img_stems == mask_stems:
        print(f'\n✓ All {len(img_stems)} image-mask pairs are properly matched')
    else:
        missing_masks = img_stems - mask_stems
        missing_imgs = mask_stems - img_stems
        if missing_masks:
            print(f'\n⚠ Warning: {len(missing_masks)} images have no corresponding masks')
        if missing_imgs:
            print(f'\n⚠ Warning: {len(missing_imgs)} masks have no corresponding images')
    
    return len(img_stems), len(mask_stems)

if __name__ == '__main__':
    print('='*60)
    print('UAVScenes Data Preparation for UNet')
    print('='*60)
    print()
    
    num_imgs, num_masks = prepare_uavscenes_data()
    
    print('\n' + '='*60)
    print('Next steps:')
    print('='*60)
    print('1. Run dataset statistics: python3 uavscenes_dataset_stats.py')
    print('2. Create train/val split: python3 split_uavscenes_data.py')
    print('3. Start training with: python3 train.py --epochs 10 --classes 26')
    print('='*60)

