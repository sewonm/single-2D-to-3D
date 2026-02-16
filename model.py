"""
CNN model for single-image 3D voxel reconstruction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelReconstructionCNN(nn.Module):
    """
    Simple CNN encoder-decoder for image to voxel reconstruction.

    Architecture:
        - Encoder: 2D CNN to extract image features
        - Decoder: 3D transposed convolutions to generate voxel grid
    """

    def __init__(self, voxel_size=32, latent_dim=512):
        """
        Args:
            voxel_size: output voxel grid dimension (voxel_size^3)
            latent_dim: dimension of latent representation
        """
        super(VoxelReconstructionCNN, self).__init__()

        self.voxel_size = voxel_size
        self.latent_dim = latent_dim

        # 2D Encoder (image -> latent)
        # Input: (1, 128, 128)
        self.encoder = nn.Sequential(
            # Conv1: (1, 128, 128) -> (32, 64, 64)
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Conv2: (32, 64, 64) -> (64, 32, 32)
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Conv3: (64, 32, 32) -> (128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Conv4: (128, 16, 16) -> (256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Conv5: (256, 8, 8) -> (512, 4, 4)
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Fully connected to latent representation
        self.fc_encode = nn.Sequential(
            nn.Linear(512 * 4 * 4, latent_dim),
            nn.ReLU(inplace=True)
        )

        # 3D Decoder (latent -> voxels)
        # Start from small 3D feature map
        initial_size = voxel_size // 8  # 4 for voxel_size=32

        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, 256 * initial_size * initial_size * initial_size),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            # Deconv1: (256, 4, 4, 4) -> (128, 8, 8, 8)
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            # Deconv2: (128, 8, 8, 8) -> (64, 16, 16, 16)
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # Deconv3: (64, 16, 16, 16) -> (32, 32, 32, 32)
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # Final: (32, 32, 32, 32) -> (1, 32, 32, 32)
            nn.Conv3d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # Output in [0, 1] for occupancy
        )

        self.initial_size = initial_size

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: input images of shape (batch, 1, H, W)

        Returns:
            voxel grids of shape (batch, 1, D, H, W)
        """
        batch_size = x.size(0)

        # Encode image to latent
        x = self.encoder(x)  # (batch, 512, 4, 4)
        x = x.view(batch_size, -1)  # Flatten
        latent = self.fc_encode(x)  # (batch, latent_dim)

        # Decode latent to voxels
        x = self.fc_decode(latent)  # (batch, 256*4*4*4)
        x = x.view(batch_size, 256, self.initial_size, self.initial_size, self.initial_size)
        voxels = self.decoder(x)  # (batch, 1, 32, 32, 32)

        return voxels


class VoxelLoss(nn.Module):
    """
    Loss function for voxel reconstruction.
    Combines binary cross-entropy with optional smoothness regularization.
    """

    def __init__(self, bce_weight=1.0, smooth_weight=0.0):
        """
        Args:
            bce_weight: weight for binary cross-entropy loss
            smooth_weight: weight for smoothness regularization
        """
        super(VoxelLoss, self).__init__()
        self.bce_weight = bce_weight
        self.smooth_weight = smooth_weight
        self.bce = nn.BCELoss()

    def forward(self, pred_voxels, target_voxels):
        """
        Compute loss.

        Args:
            pred_voxels: predicted voxels (batch, 1, D, H, W)
            target_voxels: target voxels (batch, 1, D, H, W)

        Returns:
            total loss
        """
        # Binary cross-entropy loss
        bce_loss = self.bce(pred_voxels, target_voxels)
        total_loss = self.bce_weight * bce_loss

        # Optional: Smoothness regularization (TV loss)
        if self.smooth_weight > 0:
            smooth_loss = self._total_variation_3d(pred_voxels)
            total_loss = total_loss + self.smooth_weight * smooth_loss

        return total_loss

    def _total_variation_3d(self, voxels):
        """
        Compute 3D total variation for smoothness.
        """
        tv_x = torch.mean(torch.abs(voxels[:, :, 1:, :, :] - voxels[:, :, :-1, :, :]))
        tv_y = torch.mean(torch.abs(voxels[:, :, :, 1:, :] - voxels[:, :, :, :-1, :]))
        tv_z = torch.mean(torch.abs(voxels[:, :, :, :, 1:] - voxels[:, :, :, :, :-1]))
        return tv_x + tv_y + tv_z


def count_parameters(model):
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test model
    model = VoxelReconstructionCNN(voxel_size=32)
    print(f"Model parameters: {count_parameters(model):,}")

    # Test forward pass
    dummy_input = torch.randn(4, 1, 128, 128)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
