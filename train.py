import argparse
import logging
import os
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

import wandb
from evaluate import evaluate
from unet import UNet
from utils.data_loading import BasicDataset, CarvanaDataset
from utils.dice_score import dice_loss


dir_img = Path('./data/imgs/')
dir_mask = Path('./data/masks/')
dir_checkpoint = Path('./checkpoints/')

KNOWN_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def normalize_sample_id(text: str) -> str:
    """
    Normalize ids from split files to dataset ids.

    Important:
    UAVScenes filenames often look like `1658132926.697369440.jpg`.
    If a split file stores only the stem `1658132926.697369440`, using Path(...).stem
    would incorrectly turn it into `1658132926` because `.697369440` is treated like a suffix.

    So:
    - if the input has a real image/mask extension, strip only that extension
    - otherwise keep the full name as-is
    """
    raw = str(text).strip()
    if not raw:
        return raw

    p = Path(raw)
    suffix = p.suffix.lower()
    if suffix in KNOWN_EXTS:
        return p.stem
    return p.name



def read_split_file(split_path: Path) -> List[str]:
    items: List[str] = []
    with split_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            items.append(normalize_sample_id(line))
    return items



def build_subset_from_split(dataset, split_path: Path) -> Subset:
    split_ids = read_split_file(split_path)
    dataset_id_to_index = {normalize_sample_id(sample_id): i for i, sample_id in enumerate(dataset.ids)}

    missing = [sample_id for sample_id in split_ids if sample_id not in dataset_id_to_index]
    if missing:
        preview = ', '.join(missing[:10])
        raise FileNotFoundError(
            f'Some ids from split file were not found in the dataset: {preview}'
            f'{" ..." if len(missing) > 10 else ""}'
        )

    indices = [dataset_id_to_index[sample_id] for sample_id in split_ids]
    return Subset(dataset, indices)



def create_datasets(img_scale: float,
                    val_percent: float,
                    seed: int,
                    train_split: Optional[str],
                    val_split: Optional[str]):
    try:
        dataset = CarvanaDataset(dir_img, dir_mask, img_scale)
    except (AssertionError, RuntimeError, IndexError):
        dataset = BasicDataset(dir_img, dir_mask, img_scale)

    if train_split and val_split:
        train_set = build_subset_from_split(dataset, Path(train_split))
        val_set = build_subset_from_split(dataset, Path(val_split))

        train_indices = set(train_set.indices)
        val_indices = set(val_set.indices)
        overlap = train_indices & val_indices
        if overlap:
            raise ValueError(f'Train and val splits overlap. Overlap count: {len(overlap)}')
    else:
        n_val = int(len(dataset) * val_percent)
        n_train = len(dataset) - n_val
        train_set, val_set = random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(seed)
        )

    return dataset, train_set, val_set



def compute_class_weights(train_set: Subset,
                          n_classes: int,
                          device: torch.device,
                          max_weight: float = 8.0) -> torch.Tensor:
    counts = torch.zeros(n_classes, dtype=torch.float64)

    logging.info('Computing class weights from the training set...')
    for idx in tqdm(range(len(train_set)), desc='Counting class pixels', unit='img'):
        sample = train_set[idx]
        mask = sample['mask']
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask)
        mask = mask.long().view(-1)
        bincount = torch.bincount(mask, minlength=n_classes).double()
        counts += bincount

    if counts.sum() == 0:
        logging.warning('Class frequency counting failed, using equal weights.')
        return torch.ones(n_classes, dtype=torch.float32, device=device)

    freq = counts / counts.sum()
    weights = 1.0 / torch.sqrt(torch.clamp(freq, min=1e-12))
    weights = weights / weights.mean()
    weights = torch.clamp(weights, min=0.5, max=max_weight)

    logging.info(f'Class pixel counts: {counts.tolist()}')
    logging.info(f'Class frequencies: {[round(x, 8) for x in freq.tolist()]}')
    logging.info(f'Class weights: {[round(x, 4) for x in weights.tolist()]}')

    return weights.to(device=device, dtype=torch.float32)



def save_checkpoint(model, dataset, epoch: int, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = model.state_dict()
    state_dict['mask_values'] = dataset.mask_values
    torch.save(state_dict, str(save_path))



def train_one_epoch(model,
                    train_loader,
                    optimizer,
                    criterion,
                    grad_scaler,
                    device: torch.device,
                    epoch: int,
                    epochs: int,
                    amp: bool,
                    gradient_clipping: float) -> float:
    model.train()
    epoch_loss = 0.0
    sample_count = 0

    with tqdm(total=len(train_loader.dataset), desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
        for batch in train_loader:
            images = batch['image']
            true_masks = batch['mask']

            assert images.shape[1] == model.n_channels, (
                f'Network expects {model.n_channels} input channels, '
                f'but loaded images have {images.shape[1]} channels.'
            )

            images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last, non_blocking=True)
            true_masks = true_masks.to(device=device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu', enabled=amp):
                masks_pred = model(images)

                if model.n_classes == 1:
                    loss = criterion(masks_pred.squeeze(1), true_masks.float())
                    loss = loss + dice_loss(
                        torch.sigmoid(masks_pred.squeeze(1)),
                        true_masks.float(),
                        multiclass=False
                    )
                else:
                    ce_loss = criterion(masks_pred, true_masks)
                    pred_probs = F.softmax(masks_pred, dim=1).float()
                    true_one_hot = F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float()
                    d_loss = dice_loss(pred_probs, true_one_hot, multiclass=True)
                    loss = ce_loss + d_loss

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            batch_size = images.shape[0]
            epoch_loss += loss.item() * batch_size
            sample_count += batch_size

            pbar.update(batch_size)
            pbar.set_postfix(loss=f'{loss.item():.4f}')

    return epoch_loss / max(sample_count, 1)



def train_model(
        model,
        device,
        epochs: int = 50,
        batch_size: int = 8,
        learning_rate: float = 1e-4,
        val_percent: float = 0.1,
        save_checkpoint_every_epoch: bool = True,
        img_scale: float = 0.5,
        amp: bool = True,
        weight_decay: float = 1e-4,
        gradient_clipping: float = 1.0,
        train_split: Optional[str] = None,
        val_split: Optional[str] = None,
        num_workers: int = 8,
        seed: int = 42,
        use_class_weights: bool = True,
):
    dataset, train_set, val_set = create_datasets(
        img_scale=img_scale,
        val_percent=val_percent,
        seed=seed,
        train_split=train_split,
        val_split=val_split,
    )

    n_train = len(train_set)
    n_val = len(val_set)

    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(num_workers > 0)
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)

    experiment = wandb.init(mode='disabled')
    experiment.config.update(
        dict(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            val_percent=val_percent,
            img_scale=img_scale,
            amp=amp,
            train_split=train_split,
            val_split=val_split,
            num_workers=num_workers,
            seed=seed,
            use_class_weights=use_class_weights,
        )
    )

    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size:   {n_train}
        Validation size: {n_val}
        Device:          {device.type}
        Images scaling:  {img_scale}
        Mixed Precision: {amp}
        Train split:     {train_split if train_split else 'random_split'}
        Val split:       {val_split if val_split else 'random_split'}
        Num workers:     {num_workers}
        Seed:            {seed}
    ''')

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    use_amp = amp and device.type == 'cuda'
    if amp and device.type != 'cuda':
        logging.warning('AMP was requested but CUDA is not available. AMP will be disabled.')
    grad_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if model.n_classes > 1:
        if use_class_weights:
            class_weights = compute_class_weights(train_set, model.n_classes, device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    best_val_score = -1.0
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            grad_scaler=grad_scaler,
            device=device,
            epoch=epoch,
            epochs=epochs,
            amp=use_amp,
            gradient_clipping=gradient_clipping,
        )

        if n_val > 0:
            val_score = evaluate(model, val_loader, device, use_amp)
            scheduler.step(val_score)
        else:
            val_score = -1.0

        current_lr = optimizer.param_groups[0]['lr']
        logging.info(
            f'Epoch {epoch}: train loss={train_loss:.6f}, '
            f'val Dice={val_score:.6f}, lr={current_lr:.8f}'
        )

        experiment.log({
            'epoch': epoch,
            'train loss': train_loss,
            'validation Dice': val_score,
            'learning rate': current_lr,
        })

        if n_val > 0 and val_score > best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            save_checkpoint(model, dataset, epoch, dir_checkpoint / 'best_model.pth')
            logging.info(f'Best model updated at epoch {epoch}, val Dice={val_score:.6f}')

        if save_checkpoint_every_epoch:
            save_checkpoint(model, dataset, epoch, dir_checkpoint / f'checkpoint_epoch{epoch}.pth')
            logging.info(f'Checkpoint {epoch} saved!')

    save_checkpoint(model, dataset, epochs, dir_checkpoint / 'last_model.pth')
    logging.info(f'Final model saved to {dir_checkpoint / "last_model.pth"}')
    if best_epoch != -1:
        logging.info(f'Best model: epoch {best_epoch}, val Dice={best_val_score:.6f}')



def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=8, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=1e-4,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default='', help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=0.5, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100) when no split files are provided')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision on CUDA')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')
    parser.add_argument('--train-split', type=str, default='', help='Path to train split txt file')
    parser.add_argument('--val-split', type=str, default='', help='Path to val split txt file')
    parser.add_argument('--num-workers', type=int, default=min(8, os.cpu_count() or 1),
                        help='Number of dataloader worker processes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--disable-class-weights', action='store_true', default=False,
                        help='Disable automatic class weights for CrossEntropyLoss')
    parser.add_argument('--no-save-every-epoch', action='store_true', default=False,
                        help='Only save best_model.pth and last_model.pth')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    set_seed(args.seed)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    model = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)
    model = model.to(memory_format=torch.channels_last)

    logging.info(
        f'Network:\n'
        f'\t{model.n_channels} input channels\n'
        f'\t{model.n_classes} output channels (classes)\n'
        f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling'
    )

    if args.load:
        state_dict = torch.load(args.load, map_location=device)
        if 'mask_values' in state_dict:
            del state_dict['mask_values']
        model.load_state_dict(state_dict)
        logging.info(f'Model loaded from {args.load}')

    model.to(device=device)

    try:
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            amp=args.amp,
            train_split=args.train_split or None,
            val_split=args.val_split or None,
            num_workers=args.num_workers,
            seed=args.seed,
            use_class_weights=not args.disable_class_weights,
            save_checkpoint_every_epoch=not args.no_save_every_epoch,
        )
    except torch.cuda.OutOfMemoryError:
        logging.error(
            'Detected OutOfMemoryError! '
            'Please reduce batch size, or enable AMP with --amp, or use a larger scale reduction.'
        )
        torch.cuda.empty_cache()
        raise
