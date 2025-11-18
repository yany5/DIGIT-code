"""
digit_force_regression
=====================

This module provides a complete training pipeline for regressing a normal
force value from a tactile image captured by a DIGIT sensor (or any
similar visuotactile sensor).  It implements a small convolutional
neural network as a feature extractor followed by a few fully
connected layers to output a single force value.  The training script
handles data loading, training/validation splitting based on
experiment identifiers, optional data augmentation, early stopping and
model checkpointing.

Example usage (from a terminal)::

    # 训练
    python digit_force_regression.py \
        --csv-path path/to/dataset.csv \
        --image-root path/to/images \
        --val-experiments 9 \
        --test-experiments 10 \
        --epochs 50 \
        --batch-size 32 \
        --learning-rate 1e-3 \
        --weight-decay 1e-4 \
        --output-dir runs/exp1

    # 使用训练好的模型对单张图像做预测
    python digit_force_regression.py \
        --csv-path dummy.csv \
        --output-dir runs/exp1 \
        --predict-image /path/to/image.png

The CSV file should contain at least two columns:

* ``image_path`` – relative or absolute path to each image file
* ``force`` – the corresponding normal force value (float)

An optional column ``experiment_id`` can be used to group samples by
experiment; this is important to avoid train/validation leakage when
splitting the dataset.  See the ``split_by_experiment`` function
documentation for details.

Note: this script relies on PyTorch (`torch`) and torchvision.  You
must install them in your environment (e.g. via pip install
torch torchvision) before running it.  The code is designed to be
readable and easy to adapt – feel free to modify the network
architecture, augmentations or training parameters as needed for your
application.

Author: OpenAI Assistant
"""

import argparse
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


@dataclass
class Config:
    """Configuration for training and evaluation."""

    csv_path: str
    image_root: Optional[str]
    val_experiments: List[int]
    test_experiments: List[int]
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    img_height: int = 240
    img_width: int = 320
    channels: int = 3
    num_workers: int = 4
    patience: int = 5  # Early stopping patience
    output_dir: str = "runs"
    use_huber: bool = False

    # 新增：单张图片预测相关配置（不会影响原来的训练逻辑）
    predict_image: Optional[str] = None
    checkpoint_path: Optional[str] = None


class DigitForceDataset(Dataset):
    """
    A PyTorch dataset for loading DIGIT tactile images and corresponding
    normal force labels from a CSV file.

    The CSV file is expected to contain at least two columns:

    * ``image_path``: path to the image file (relative to ``image_root`` or
      absolute)
    * ``force``: the numeric force value

    Optionally a column ``experiment_id`` can be present to allow
    grouping of samples by experiment/trial.  This helps avoid data
    leakage when splitting into train/validation/test sets.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file containing annotations.
    image_root : Optional[str], default None
        A root directory prepended to the ``image_path`` in the CSV.
    transform : Optional[transforms.Compose], default None
        A torchvision transform applied to the loaded image.  It should
        convert the image to a tensor and optionally perform data
        augmentation.
    """

    def __init__(self, csv_path: str, image_root: Optional[str] = None,
                 transform: Optional[transforms.Compose] = None) -> None:
        self.csv_path = csv_path
        self.image_root = image_root
        self.transform = transform

        self.df = pd.read_csv(csv_path)
        if 'image_path' not in self.df.columns or 'force' not in self.df.columns:
            raise ValueError("CSV must contain 'image_path' and 'force' columns")
        self.image_paths = self.df['image_path'].tolist()
        self.forces = self.df['force'].astype(float).tolist()
        # experiment_id is optional
        self.experiment_ids = (self.df['experiment_id'].tolist()
                               if 'experiment_id' in self.df.columns else None)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Load image
        img_path = self.image_paths[idx]
        if self.image_root and not os.path.isabs(img_path):
            img_path = os.path.join(self.image_root, img_path)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)
        else:
            # Default to simple ToTensor if no transform provided
            image = transforms.ToTensor()(image)

        force = torch.tensor(self.forces[idx], dtype=torch.float32)
        return image, force

    def get_experiment_id(self, idx: int) -> Optional[int]:
        return self.experiment_ids[idx] if self.experiment_ids is not None else None


def split_by_experiment(dataset: DigitForceDataset,
                        val_experiments: List[int],
                        test_experiments: List[int]) -> Tuple[Subset, Subset, Subset]:
    """
    Split a ``DigitForceDataset`` into train/validation/test subsets based on
    experiment identifiers.

    Using experiment-level splits ensures that all samples from a given
    experiment are assigned to the same subset, preventing leakage of
    very similar frames between training and evaluation sets.  If
    ``experiment_id`` is not present in the dataset, all samples are
    assumed to come from a single experiment and a random split is
    performed instead.
    """

    indices = list(range(len(dataset)))
    exp_ids = [dataset.get_experiment_id(i) for i in indices]

    if None in exp_ids:
        # No experiment ids provided, perform a random split (80/10/10)
        random.shuffle(indices)
        n = len(indices)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)
        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]
        return (Subset(dataset, train_idx),
                Subset(dataset, val_idx),
                Subset(dataset, test_idx))

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for i, exp_id in enumerate(exp_ids):
        if exp_id in test_experiments:
            test_idx.append(i)
        elif exp_id in val_experiments:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


class ForceRegressor(nn.Module):
    """
    A simple convolutional neural network for image-based force regression.

    The model comprises a few convolutional layers to extract spatial
    features, followed by global average pooling and a small fully
    connected regression head.  It is intentionally lightweight to
    reduce overfitting on small datasets.  Adjust the number of
    filters/layers as needed.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Global average pooling to convert (B, C, H, W) -> (B, C, 1, 1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = self.regressor(x)
        return x.view(-1)


def train_epoch(model: nn.Module, loader: DataLoader,
                criterion: nn.Module, optimizer: optim.Optimizer,
                device: torch.device) -> float:
    """Train for one epoch and return the average loss."""
    model.train()
    running_loss = 0.0
    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """
    Evaluate the model on a validation or test set.

    Returns the average loss and mean absolute error (MAE).
    """
    model.eval()
    running_loss = 0.0
    running_abs_err = 0.0
    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * imgs.size(0)
        running_abs_err += torch.abs(outputs - targets).sum().item()
    avg_loss = running_loss / len(loader.dataset)
    avg_mae = running_abs_err / len(loader.dataset)
    return avg_loss, avg_mae


def prepare_transforms(config: Config, training: bool = True) -> transforms.Compose:
    """
    Construct torchvision transforms for data augmentation and preprocessing.

    The following augmentations are applied during training:

    * Random crop/pad: simulate small shifts in contact location
    * Random horizontal flip
    * Color jitter: random brightness/contrast changes (for RGB images)
    * Additive Gaussian noise (implemented manually as a lambda transform)

    All images are resized to ``config.img_height`` × ``config.img_width`` and
    converted to tensors scaled to [0, 1].  You can extend this function
    with additional augmentations if needed.
    """
    transform_list: List[transforms.Compose] = []
    # Resize to desired dimensions
    transform_list.append(transforms.Resize((config.img_height, config.img_width)))
    if training:
        # Random crop or pad by a small amount (e.g. ±5 pixels)
        pad_size = 5
        transform_list.append(transforms.Pad(padding=pad_size, fill=0))
        transform_list.append(transforms.RandomCrop((config.img_height, config.img_width)))
        # Random horizontal flip to simulate mirror contacts
        transform_list.append(transforms.RandomHorizontalFlip())
        # Random color jitter for RGB images
        transform_list.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))
    # Convert to tensor
    transform_list.append(transforms.ToTensor())
    if training:
        # Add Gaussian noise
        def add_noise(img: torch.Tensor) -> torch.Tensor:
            noise = torch.randn_like(img) * 0.02
            return torch.clamp(img + noise, 0.0, 1.0)
        transform_list.append(transforms.Lambda(add_noise))
    return transforms.Compose(transform_list)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Train a CNN to regress normal force from tactile images "
                    "or predict force for a single image."
    )
    parser.add_argument('--csv-path', type=str, required=True,
                        help='Path to CSV file containing image paths, forces and optional experiment ids')
    parser.add_argument('--image-root', type=str, default=None,
                        help='Root directory for image paths (if image paths in CSV are relative)')
    parser.add_argument('--val-experiments', type=str, default='',
                        help='Comma-separated list of experiment ids for validation set')
    parser.add_argument('--test-experiments', type=str, default='',
                        help='Comma-separated list of experiment ids for test set')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for DataLoader')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay (L2 regularisation)')
    parser.add_argument('--img-height', type=int, default=240, help='Image height after resizing')
    parser.add_argument('--img-width', type=int, default=320, help='Image width after resizing')
    parser.add_argument('--channels', type=int, default=3, help='Number of channels (3 for RGB, 1 for grayscale)')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of DataLoader workers')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience (epochs)')
    parser.add_argument('--output-dir', type=str, default='runs', help='Directory to save models and logs')
    parser.add_argument('--use-huber', action='store_true', help='Use Huber loss instead of MSE')

    # 新增：推理模式参数
    parser.add_argument('--predict-image', type=str, default=None,
                        help='If set, run single-image prediction using a trained model instead of training.')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                        help='Path to model checkpoint for prediction '
                             '(default: <output_dir>/best_model.pt).')

    args = parser.parse_args()
    # Parse experiment lists
    val_experiments = [int(x) for x in args.val_experiments.split(',') if x.strip()]
    test_experiments = [int(x) for x in args.test_experiments.split(',') if x.strip()]
    return Config(
        csv_path=args.csv_path,
        image_root=args.image_root,
        val_experiments=val_experiments,
        test_experiments=test_experiments,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        img_height=args.img_height,
        img_width=args.img_width,
        channels=args.channels,
        num_workers=args.num_workers,
        patience=args.patience,
        output_dir=args.output_dir,
        use_huber=args.use_huber,
        predict_image=args.predict_image,
        checkpoint_path=args.checkpoint_path,
    )


def main(config: Config) -> None:
    # Ensure output directory exists
    os.makedirs(config.output_dir, exist_ok=True)

    # Prepare transformations
    train_transform = prepare_transforms(config, training=True)
    eval_transform = prepare_transforms(config, training=False)

    # Load full dataset
    full_dataset = DigitForceDataset(csv_path=config.csv_path,
                                     image_root=config.image_root,
                                     transform=None)
    # We'll apply transforms per-subset below

    # Split dataset by experiments
    train_subset, val_subset, test_subset = split_by_experiment(full_dataset,
                                                                config.val_experiments,
                                                                config.test_experiments)
    # Wrap subsets with transforms (can't pass transforms into Subset directly)
    train_dataset = TransformingSubset(train_subset, train_transform)
    val_dataset = TransformingSubset(val_subset, eval_transform)
    test_dataset = TransformingSubset(test_subset, eval_transform)

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                              num_workers=config.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False,
                             num_workers=config.num_workers, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ForceRegressor(in_channels=config.channels)
    model.to(device)

    # Choose loss function
    criterion: nn.Module
    if config.use_huber:
        criterion = nn.SmoothL1Loss()  # Huber loss
        # You could tweak beta if needed; default is 1.0
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_path = os.path.join(config.output_dir, 'best_model.pt')

    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:03d}: train_loss={train_loss:.4f}, "
              f"val_loss={val_loss:.4f}, val_mae={val_mae:.4f}")
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print("Early stopping triggered: no improvement in validation loss")
                break

    # Load best model for testing
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_mae = evaluate(model, test_loader, criterion, device)
    print(f"Test results: loss={test_loss:.4f}, MAE={test_mae:.4f}")


class TransformingSubset(Dataset):
    """
    A thin wrapper to apply a transform to a subset of another dataset.

    When using ``torch.utils.data.Subset``, the original dataset's
    transform is baked in; to apply different transforms to train/val
    splits we wrap subsets with this class, which forwards calls to
    the underlying subset and then applies a user-provided transform.
    """

    def __init__(self, subset: Subset, transform: transforms.Compose) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, force = self.subset[index]
        # ``subset`` returns an image tensor or PIL depending on original
        # dataset's transform; we detect and convert accordingly
        if isinstance(img, Image.Image):
            img = self.transform(img)
        else:
            # If original dataset already returned a tensor, we need
            # to convert back to PIL to apply transforms like ColorJitter
            # However, this code path should not be hit because we pass
            # transform=None into ``DigitForceDataset`` for the base
            # dataset.  We include it for completeness.
            pil_img = transforms.ToPILImage()(img)
            img = self.transform(pil_img)
        return img, force


# ----------------- 新增：单张图片预测函数 -----------------


def predict_single_image(config: Config) -> None:
    """
    使用训练好的模型，对 config.predict_image 指定的单张图片进行法向力预测。

    注意：
    - 如果找到 checkpoint（best_model.pt），就加载它进行预测；
    - 如果找不到 checkpoint，则使用随机初始化的模型进行预测，
      这时输出的数值没有物理意义，只是为了测试流程是否跑通。
    """
    if config.predict_image is None:
        raise ValueError("predict_image is None, nothing to predict.")

    # 决定使用哪个 checkpoint
    checkpoint_path = config.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.output_dir, "best_model.pt")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 和验证集一样的预处理（不做数据增强）
    transform = prepare_transforms(config, training=False)

    # 构建模型
    model = ForceRegressor(in_channels=config.channels).to(device)

    # 如果有 checkpoint 就加载，没有就用随机权重
    if os.path.exists(checkpoint_path):
        print(f"[INFO] Loading trained checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"[WARN] Checkpoint not found: {checkpoint_path}")
        print("[WARN] Using randomly initialized model. Prediction is NOT physically meaningful.")

    model.eval()

    # 读取图像并预测
    img_path = config.predict_image
    if not os.path.exists(img_path):
        print(f"[ERROR] Image not found: {img_path}")
        return

    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)  # [1, C, H, W]

    with torch.no_grad():
        pred_force = model(img_tensor)  # shape [1]
        force_value = float(pred_force.item())

    print(f"Image: {img_path}")
    print(f"Predicted force: {force_value:.6f}")


if __name__ == '__main__':
    cfg = parse_args()
    # 如果指定了 --predict-image，就直接做单张预测；否则按原逻辑训练+测试
    if cfg.predict_image is not None:
        predict_single_image(cfg)
    else:
        main(cfg)
