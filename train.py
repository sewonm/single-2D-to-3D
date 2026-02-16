"""
Training script for voxel reconstruction model.
"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from model import VoxelReconstructionCNN, VoxelLoss, count_parameters
from dataset import get_dataloader
from utils import voxel_to_mesh


def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train for one epoch.

    Args:
        model: the neural network model
        dataloader: training data loader
        criterion: loss function
        optimizer: optimizer
        device: torch device

    Returns:
        average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        voxels = batch['voxels'].to(device)

        # Forward pass
        pred_voxels = model(images)
        loss = criterion(pred_voxels, voxels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track loss
        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, dataloader, criterion, device):
    """
    Validate the model.

    Args:
        model: the neural network model
        dataloader: validation data loader
        criterion: loss function
        device: torch device

    Returns:
        average loss, IoU score
    """
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch in pbar:
            images = batch['image'].to(device)
            voxels = batch['voxels'].to(device)

            # Forward pass
            pred_voxels = model(images)
            loss = criterion(pred_voxels, voxels)

            # Calculate IoU
            pred_binary = (pred_voxels > 0.5).float()
            intersection = (pred_binary * voxels).sum(dim=[1, 2, 3, 4])
            union = ((pred_binary + voxels) > 0).float().sum(dim=[1, 2, 3, 4])
            iou = (intersection / (union + 1e-8)).mean()

            total_loss += loss.item()
            total_iou += iou.item()
            num_batches += 1

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'iou': f'{iou.item():.4f}'})

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches

    return avg_loss, avg_iou


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """
    Save model checkpoint.
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, filepath)
    print(f"Checkpoint saved: {filepath}")


def plot_training_curves(train_losses, val_losses, val_ious, save_path):
    """
    Plot and save training curves.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curves
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    # IoU curve
    ax2.plot(val_ious, label='Val IoU', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('IoU')
    ax2.set_title('Validation IoU')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train 3D reconstruction model')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='models', help='Output directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--voxel_size', type=int, default=32, help='Voxel grid dimension')
    parser.add_argument('--latent_dim', type=int, default=512, help='Latent dimension')
    parser.add_argument('--smooth_weight', type=float, default=0.0, help='Smoothness regularization weight')
    parser.add_argument('--save_every', type=int, default=10, help='Save checkpoint every N epochs')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = VoxelReconstructionCNN(
        voxel_size=args.voxel_size,
        latent_dim=args.latent_dim
    ).to(device)

    print(f"Model created with {count_parameters(model):,} parameters")

    # Loss and optimizer
    criterion = VoxelLoss(bce_weight=1.0, smooth_weight=args.smooth_weight)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Data loaders
    train_loader = get_dataloader(
        args.data_dir,
        split='train',
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = get_dataloader(
        args.data_dir,
        split='test',
        batch_size=args.batch_size,
        shuffle=False
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Training loop
    train_losses = []
    val_losses = []
    val_ious = []
    best_val_loss = float('inf')

    print("\nStarting training...\n")

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        print("-" * 50)

        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)

        # Validate
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_ious.append(val_iou)

        # Update learning rate
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']

        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val IoU: {val_iou:.4f}")
        if new_lr != old_lr:
            print(f"  Learning rate reduced: {old_lr:.6f} -> {new_lr:.6f}")
        print()

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(args.output_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, best_model_path)

        # Save periodic checkpoints
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)

    # Save final model
    final_model_path = os.path.join(args.output_dir, 'final_model.pth')
    save_checkpoint(model, optimizer, args.epochs, val_losses[-1], final_model_path)

    # Plot training curves
    curves_path = os.path.join(args.output_dir, 'training_curves.png')
    plot_training_curves(train_losses, val_losses, val_ious, curves_path)

    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
