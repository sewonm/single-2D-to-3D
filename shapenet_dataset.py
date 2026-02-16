"""
Dataset loader for ShapeNet and other real 3D model datasets.
Supports loading .obj files and converting them to voxel grids.
"""
import os
import numpy as np
import trimesh
from PIL import Image
import pickle
from tqdm import tqdm
import torch
from torch.utils.data import Dataset


def load_obj_as_voxels(obj_path, voxel_size=32, normalize=True):
    """
    Load .obj file and convert to voxel grid.

    Args:
        obj_path: path to .obj file
        voxel_size: resolution of voxel grid
        normalize: whether to normalize mesh to unit cube

    Returns:
        voxel grid of shape (voxel_size, voxel_size, voxel_size)
    """
    try:
        # Load mesh
        mesh = trimesh.load(obj_path, force='mesh')

        if not isinstance(mesh, trimesh.Trimesh):
            # If it's a scene, get the first mesh
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            else:
                print(f"Warning: Could not load {obj_path} as mesh")
                return None

        # Normalize to unit cube if requested
        if normalize:
            # Center the mesh
            mesh.vertices -= mesh.centroid

            # Scale to fit in unit cube
            max_extent = np.max(mesh.extents)
            if max_extent > 0:
                scale = 0.9 / max_extent  # 0.9 to leave some margin
                mesh.vertices *= scale

        # Convert to voxels
        # Create voxel grid in range [-0.5, 0.5]
        voxels = mesh.voxelized(pitch=1.0/voxel_size).matrix

        # Ensure correct size
        if voxels.shape[0] != voxel_size:
            # Pad or crop to desired size
            result = np.zeros((voxel_size, voxel_size, voxel_size), dtype=np.float32)

            min_dim = min(voxels.shape[0], voxel_size)
            start = (voxel_size - min_dim) // 2

            result[start:start+min_dim,
                   start:start+min_dim,
                   start:start+min_dim] = voxels[:min_dim, :min_dim, :min_dim]
            voxels = result

        return voxels.astype(np.float32)

    except Exception as e:
        print(f"Error loading {obj_path}: {e}")
        return None


def render_mesh_to_image(obj_path, image_size=128, background='white'):
    """
    Render mesh from .obj file to 2D image using simple projection.

    Args:
        obj_path: path to .obj file
        image_size: output image size
        background: 'white' or 'black'

    Returns:
        PIL Image (grayscale)
    """
    try:
        mesh = trimesh.load(obj_path, force='mesh')

        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        # Center and normalize mesh
        mesh.vertices -= mesh.centroid
        max_extent = np.max(mesh.extents)
        if max_extent > 0:
            mesh.vertices *= 0.8 / max_extent

        # Project vertices to 2D (orthographic projection from front view)
        vertices_2d = mesh.vertices[:, [0, 2]]  # X and Z coordinates

        # Map to image coordinates
        vertices_2d = (vertices_2d + 0.5) * image_size
        vertices_2d = vertices_2d.astype(np.int32)

        # Create image
        if background == 'white':
            image = np.ones((image_size, image_size), dtype=np.uint8) * 255
            color = 0
        else:
            image = np.zeros((image_size, image_size), dtype=np.uint8)
            color = 255

        # Simple rasterization: mark occupied pixels
        # This is a simple silhouette projection
        for v in vertices_2d:
            x, y = v
            if 0 <= x < image_size and 0 <= y < image_size:
                # Draw a small circle for each vertex
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < image_size and 0 <= ny < image_size:
                            if dx*dx + dy*dy <= 4:
                                image[ny, nx] = color

        # Fill interior (simple flood fill approximation)
        # For now, just return the vertex projection

        return Image.fromarray(image)

    except Exception as e:
        print(f"Error rendering {obj_path}: {e}")
        return None


def create_dataset_from_objs(obj_dir, output_dir, voxel_size=32, image_size=128,
                             max_samples=None, category='objects'):
    """
    Create training dataset from directory of .obj files.

    Args:
        obj_dir: directory containing .obj files
        output_dir: where to save processed dataset
        voxel_size: voxel grid resolution
        image_size: rendered image size
        max_samples: limit number of samples (None for all)
        category: object category name
    """
    # Find all .obj files
    obj_files = []
    for root, dirs, files in os.walk(obj_dir):
        for file in files:
            if file.endswith('.obj'):
                obj_files.append(os.path.join(root, file))

    if max_samples:
        obj_files = obj_files[:max_samples]

    print(f"Found {len(obj_files)} .obj files in {obj_dir}")

    # Create output directories
    images_dir = os.path.join(output_dir, 'images')
    voxels_dir = os.path.join(output_dir, 'voxels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(voxels_dir, exist_ok=True)

    # Process each obj file
    dataset_info = {
        'num_samples': 0,
        'voxel_size': voxel_size,
        'image_size': image_size,
        'category': category,
        'samples': []
    }

    successful = 0

    print(f"Processing {len(obj_files)} models...")
    for idx, obj_path in enumerate(tqdm(obj_files)):
        # Convert to voxels
        voxels = load_obj_as_voxels(obj_path, voxel_size=voxel_size)
        if voxels is None:
            continue

        # Check if voxels are not empty
        if voxels.sum() == 0:
            continue

        # Render to image
        image = render_mesh_to_image(obj_path, image_size=image_size)
        if image is None:
            continue

        # Save image and voxels
        sample_id = f"{successful:05d}"
        image_path = os.path.join(images_dir, f'{sample_id}.png')
        voxels_path = os.path.join(voxels_dir, f'{sample_id}.npy')

        image.save(image_path)
        np.save(voxels_path, voxels)

        # Record metadata
        dataset_info['samples'].append({
            'id': successful,
            'shape_type': category,
            'source_obj': obj_path,
            'image_path': image_path,
            'voxels_path': voxels_path
        })

        successful += 1

    dataset_info['num_samples'] = successful

    # Save dataset info
    info_path = os.path.join(output_dir, 'dataset_info.pkl')
    with open(info_path, 'wb') as f:
        pickle.dump(dataset_info, f)

    print(f"\nDataset created successfully!")
    print(f"  Processed: {successful}/{len(obj_files)} models")
    print(f"  Images: {images_dir}")
    print(f"  Voxels: {voxels_dir}")
    print(f"  Metadata: {info_path}")

    return dataset_info


class ShapeNetDataset(Dataset):
    """
    PyTorch Dataset for ShapeNet-style data.
    Compatible with the existing VoxelDataset interface.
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
        self.category = self.dataset_info.get('category', 'objects')

        print(f"Loaded {split} dataset: {len(self.samples)} {self.category} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image_path = sample['image_path']
        image = Image.open(image_path).convert('L')
        image = np.array(image).astype(np.float32) / 255.0

        # Load voxels
        voxels_path = sample['voxels_path']
        voxels = np.load(voxels_path).astype(np.float32)

        # Convert to torch tensors
        image = torch.from_numpy(image).unsqueeze(0)
        voxels = torch.from_numpy(voxels).unsqueeze(0)

        # Apply transforms if any
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'voxels': voxels,
            'shape_type': sample['shape_type'],
            'id': sample['id']
        }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Create dataset from .obj files')
    parser.add_argument('--obj_dir', type=str, required=True,
                       help='Directory containing .obj files')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for processed dataset')
    parser.add_argument('--voxel_size', type=int, default=32,
                       help='Voxel grid resolution')
    parser.add_argument('--image_size', type=int, default=128,
                       help='Rendered image size')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to process')
    parser.add_argument('--category', type=str, default='objects',
                       help='Object category name')

    args = parser.parse_args()

    create_dataset_from_objs(
        obj_dir=args.obj_dir,
        output_dir=args.output_dir,
        voxel_size=args.voxel_size,
        image_size=args.image_size,
        max_samples=args.max_samples,
        category=args.category
    )
