"""
PyTorch dataset for 3D reconstruction.
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import os
import pickle


class VoxelDataset(Dataset):
    """
    Dataset for image to voxel reconstruction.
    """

    def __init__(self, data_dir, split='train', transform=None):
        """
        Args:
            data_dir: root data directory
            split: 'train' or 'test'
            transform: optional transforms to apply to images
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform

        # Load dataset info
        info_path = os.path.join(data_dir, split, 'dataset_info.pkl')
        with open(info_path, 'rb') as f:
            self.dataset_info = pickle.load(f)

        self.samples = self.dataset_info['samples']
        self.voxel_size = self.dataset_info['voxel_size']
        self.image_size = self.dataset_info['image_size']

        print(f"Loaded {split} dataset: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image_path = sample['image_path']
        image = Image.open(image_path).convert('L')  # Grayscale
        image = np.array(image).astype(np.float32) / 255.0

        # Load voxels
        voxels_path = sample['voxels_path']
        voxels = np.load(voxels_path).astype(np.float32)

        # Convert to torch tensors
        image = torch.from_numpy(image).unsqueeze(0)  # Add channel dimension
        voxels = torch.from_numpy(voxels).unsqueeze(0)  # Add channel dimension

        # Apply transforms if any
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'voxels': voxels,
            'shape_type': sample['shape_type'],
            'id': sample['id']
        }


def get_dataloader(data_dir, split='train', batch_size=16, shuffle=True, num_workers=0):
    """
    Create dataloader for training or testing.

    Args:
        data_dir: root data directory
        split: 'train' or 'test'
        batch_size: batch size
        shuffle: whether to shuffle data
        num_workers: number of worker processes

    Returns:
        DataLoader instance
    """
    dataset = VoxelDataset(data_dir, split=split)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader
