# evaluate_leaderboard.py (FIXED VERSION)
"""
Comprehensive academic evaluation for semantic segmentation competition.
FIXED: Handles sparse class IDs correctly by mapping to training IDs.

Standard metrics used in top conferences (CVPR/ICCV/ECCV):
- mIoU (mean Intersection over Union) - PRIMARY RANKING METRIC
- Pixel Accuracy (PA)
- Mean Accuracy (MA) 
- Frequency Weighted IoU (FWIoU)
- Per-class IoU breakdown
"""
import sys
sys.path.insert(0, './data')

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import json
from unet import UNet
from uavscenes_dataset import UAVScenesDataset
from cmap import cmap

class SemanticSegmentationEvaluator:
    """
    Standard evaluator for semantic segmentation following academic conventions.
    Handles sparse class IDs by using training IDs.
    """
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        
    def update(self, pred, target):
        """
        Update confusion matrix with a batch of predictions.
        
        Args:
            pred: Predicted mask (H, W) - using TRAINING IDs (0-7)
            target: Ground truth mask (H, W) - using TRAINING IDs (0-7)
        """
        mask = (target >= 0) & (target < self.num_classes)
        label = self.num_classes * target[mask].astype('int') + pred[mask]
        count = np.bincount(label, minlength=self.num_classes**2)
        self.confusion_matrix += count.reshape(self.num_classes, self.num_classes)
    
    def get_metrics(self):
        """
        Compute all standard metrics from confusion matrix.
        
        Returns:
            Dictionary containing:
            - mIoU: mean Intersection over Union
            - Pixel_Accuracy: overall pixel accuracy
            - Mean_Accuracy: mean of per-class accuracy
            - Frequency_Weighted_IoU: frequency weighted IoU
            - Class_IoU: IoU for each class
        """
        # Confusion matrix: rows = ground truth, cols = prediction
        hist = self.confusion_matrix
        
        # 1. Per-class IoU
        iou_per_class = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist) + 1e-10)
        
        # 2. Mean IoU (only for classes present in dataset)
        valid_classes = hist.sum(axis=1) > 0
        miou = np.nanmean(iou_per_class[valid_classes])
        
        # 3. Pixel Accuracy
        pixel_acc = np.diag(hist).sum() / (hist.sum() + 1e-10)
        
        # 4. Mean Accuracy (per-class accuracy averaged)
        acc_per_class = np.diag(hist) / (hist.sum(axis=1) + 1e-10)
        mean_acc = np.nanmean(acc_per_class[valid_classes])
        
        # 5. Frequency Weighted IoU
        freq = hist.sum(axis=1) / (hist.sum() + 1e-10)
        fwiou = (freq[freq > 0] * iou_per_class[freq > 0]).sum()
        
        return {
            'mIoU': float(miou),
            'Pixel_Accuracy': float(pixel_acc),
            'Mean_Accuracy': float(mean_acc),
            'Frequency_Weighted_IoU': float(fwiou),
            'Class_IoU': {int(i): float(iou) for i, iou in enumerate(iou_per_class)},
            'Class_Accuracy': {int(i): float(acc) for i, acc in enumerate(acc_per_class)},
            'Class_Frequency': {int(i): float(f) for i, f in enumerate(freq)}
        }

def map_original_to_train_id(target, mask_values):
    """
    Map sparse original class IDs to continuous training IDs.
    
    Args:
        target: Mask with original sparse IDs (e.g., [0,1,2,4,11,13,14,20])
        mask_values: List of original class IDs present in dataset
    
    Returns:
        Mask with training IDs (e.g., [0,1,2,3,4,5,6,7])
    
    Example:
        Original ID 0  -> Training ID 0
        Original ID 1  -> Training ID 1
        Original ID 2  -> Training ID 2
        Original ID 4  -> Training ID 3
        Original ID 11 -> Training ID 4
        ...
    """
    mapped = np.zeros_like(target)
    for train_id, original_id in enumerate(mask_values):
        mapped[target == original_id] = train_id
    return mapped

def evaluate_on_test_set(model_path, scale=0.25, num_classes=26, save_results=True):
    """
    Comprehensive evaluation on test set.
    FIXED: Properly handles sparse class IDs AND model with extra unused classes.
    
    Args:
        model_path: Path to trained model checkpoint
        scale: Image scale factor (must match training)
        num_classes: Number of classes model was TRAINED with (usually 26)
        save_results: Whether to save results to JSON file
    
    Returns:
        results: Dictionary with all evaluation metrics
    """
    print('='*80)
    print('ACADEMIC EVALUATION - UAVScenes Semantic Segmentation (FIXED V2)')
    print('='*80)
    print(f'Model: {model_path}')
    print(f'Scale: {scale}')
    print(f'Evaluation date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print('='*80)
    
    # 1. Load checkpoint first to get mask_values
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Get mask_values (the actual classes used in training)
    if 'mask_values' in checkpoint:
        mask_values = checkpoint['mask_values']
        print(f'✓ Found mask_values in checkpoint: {mask_values}')
        actual_num_classes = len(mask_values)
    else:
        # Fallback: assume standard UAVScenes classes
        mask_values = [0, 1, 2, 4, 11, 13, 14, 20]
        actual_num_classes = len(mask_values)
        print(f'⚠ mask_values not in checkpoint, using default: {mask_values}')
    
    # 2. Create model with ORIGINAL number of classes (from checkpoint)
    # This is needed to match the checkpoint's architecture
    device = torch.device('cpu')
    
    # Infer model classes from checkpoint architecture
    # Check the output layer size
    if 'outc.conv.weight' in checkpoint:
        model_num_classes = checkpoint['outc.conv.weight'].shape[0]
    else:
        model_num_classes = num_classes  # Use provided default
    
    print(f'✓ Model architecture: {model_num_classes} output classes')
    print(f'✓ Actual used classes: {actual_num_classes} (IDs: {mask_values})')
    
    model = UNet(n_channels=3, n_classes=model_num_classes, bilinear=False)
    
    # Remove mask_values before loading (it's not a model parameter)
    if 'mask_values' in checkpoint:
        del checkpoint['mask_values']
    
    model.load_state_dict(checkpoint)
    model.to(device=device)
    model.eval()
    
    print(f'✓ Model loaded successfully')
    print(f'  Note: Model has {model_num_classes} outputs, but only first {actual_num_classes} are used')
    
    # 3. Load test dataset
    test_dataset = UAVScenesDataset(split='test', scale=scale, data_dir='./data')
    test_size = len(test_dataset)
    print(f'✓ Test set loaded: {test_size} images')
    
    # 4. Initialize evaluator with ACTUAL number of classes (not model outputs)
    evaluator = SemanticSegmentationEvaluator(actual_num_classes)
    
    # 5. Evaluate all test images
    print('\nEvaluating...')
    with torch.no_grad():
        for idx in tqdm(range(test_size), desc='Processing test set'):
            sample = test_dataset[idx]
            image = sample['image'].unsqueeze(0).to(device=device, dtype=torch.float32)
            target = sample['mask'].numpy()
            
            # Map original sparse IDs to training IDs (0-7)
            target_mapped = map_original_to_train_id(target, mask_values)
            
            # Predict
            output = model(image)
            
            # IMPORTANT: Only use first N channels (where N = actual_num_classes)
            # The rest are untrained/unused
            output_used = output[:, :actual_num_classes, :, :]
            pred = output_used.argmax(dim=1)[0].cpu().numpy()
            
            # Now both pred and target_mapped are in range [0, actual_num_classes-1]
            evaluator.update(pred, target_mapped)
    
    # 6. Compute all metrics
    metrics = evaluator.get_metrics()
    
    # 7. Print results
    print('\n' + '='*80)
    print('EVALUATION RESULTS')
    print('='*80)
    
    # Main metrics (for leaderboard ranking)
    print('\n📊 PRIMARY METRICS (for ranking):')
    print('-'*80)
    print(f'  mIoU (mean IoU):              {metrics["mIoU"]*100:>6.2f}%  ← PRIMARY RANKING')
    print(f'  Pixel Accuracy:               {metrics["Pixel_Accuracy"]*100:>6.2f}%')
    print(f'  Mean Accuracy:                {metrics["Mean_Accuracy"]*100:>6.2f}%')
    print(f'  Frequency Weighted IoU:       {metrics["Frequency_Weighted_IoU"]*100:>6.2f}%')
    
    # Per-class breakdown (using original class IDs for display)
    print('\n📋 PER-CLASS RESULTS:')
    print('-'*80)
    print(f'{"Original ID":<12} {"Class Name":<25} {"IoU":<10} {"Accuracy":<10} {"Frequency":<10}')
    print('-'*80)
    
    for train_id in range(actual_num_classes):
        if metrics['Class_Frequency'][train_id] > 0:
            original_id = mask_values[train_id]
            cls_name = cmap.get(original_id, {}).get('name', 'unknown') or f'class_{original_id}'
            iou = metrics['Class_IoU'][train_id]
            acc = metrics['Class_Accuracy'][train_id]
            freq = metrics['Class_Frequency'][train_id]
            
            print(f'{original_id:<12} {cls_name:<25} {iou*100:>8.2f}% {acc*100:>9.2f}% {freq*100:>9.2f}%')
    
    print('='*80)
    
    # 8. Save results to JSON
    if save_results:
        result_dict = {
            'model_path': str(model_path),
            'scale': scale,
            'model_num_classes': model_num_classes,
            'actual_num_classes': actual_num_classes,
            'mask_values': mask_values,
            'test_set_size': test_size,
            'evaluation_date': datetime.now().isoformat(),
            'metrics': metrics,
            'note': 'Fixed V2: handles model with unused output channels'
        }
        
        output_file = Path(model_path).stem + '_evaluation_fixed.json'
        with open(output_file, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        print(f'\n✓ Results saved to: {output_file}')
    
    # 9. Print leaderboard format
    print('\n' + '='*80)
    print('LEADERBOARD SUBMISSION FORMAT:')
    print('='*80)
    print(f'Student/Team Name: [TO BE FILLED]')
    print(f'Model: UNet')
    print(f'Primary Metric (mIoU): {metrics["mIoU"]*100:.2f}%')
    print(f'Pixel Accuracy: {metrics["Pixel_Accuracy"]*100:.2f}%')
    print(f'Mean Accuracy: {metrics["Mean_Accuracy"]*100:.2f}%')
    print(f'FWIoU: {metrics["Frequency_Weighted_IoU"]*100:.2f}%')
    print('='*80)
    
    return metrics

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Academic evaluation for UAVScenes semantic segmentation competition (FIXED)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python3 evaluate_leaderboard.py --model checkpoints/checkpoint_epoch5.pth --scale 0.25

FIXED: This version correctly handles sparse class IDs by mapping them to training IDs.

Metrics computed:
  - mIoU: Primary ranking metric (mean Intersection over Union)
  - Pixel Accuracy: Overall pixel-level accuracy
  - Mean Accuracy: Average of per-class accuracies
  - FWIoU: Frequency Weighted IoU
  - Per-class IoU, Accuracy, and Frequency
        """
    )
    
    parser.add_argument('--model', '-m', required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--scale', '-s', type=float, default=0.25,
                       help='Image scale factor (must match training)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to JSON file')
    
    args = parser.parse_args()
    
    results = evaluate_on_test_set(
        model_path=args.model,
        scale=args.scale,
        save_results=not args.no_save
    )
    
    print('\n✓ Evaluation complete!')