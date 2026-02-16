"""
Generate synthetic dataset of simple 3D shapes with 2D renderings.
"""
import numpy as np
import argparse
import os
from PIL import Image
from tqdm import tqdm
import pickle

from utils import (
    create_sphere_voxels,
    create_cube_voxels,
    create_cylinder_voxels,
    render_voxel_projection,
    normalize_image
)


def generate_random_shape(voxel_size=32):
    """
    Generate a random 3D shape as voxel grid.

    Args:
        voxel_size: dimension of voxel grid

    Returns:
        voxel grid and shape type
    """
    shape_type = np.random.choice(['sphere', 'cube', 'cylinder'])

    if shape_type == 'sphere':
        radius = np.random.randint(8, voxel_size // 2 - 2)
        voxels = create_sphere_voxels(size=voxel_size, radius=radius)
    elif shape_type == 'cube':
        cube_size = np.random.randint(12, voxel_size - 6)
        voxels = create_cube_voxels(size=voxel_size, cube_size=cube_size)
    else:  # cylinder
        radius = np.random.randint(6, voxel_size // 2 - 3)
        height = np.random.randint(16, voxel_size - 4)
        voxels = create_cylinder_voxels(size=voxel_size, radius=radius, height=height)

    # Add small rotation by shifting voxels slightly
    # (simple approximation of rotation)
    if np.random.random() > 0.5:
        shift_x = np.random.randint(-3, 4)
        shift_y = np.random.randint(-3, 4)
        voxels = np.roll(voxels, shift_x, axis=0)
        voxels = np.roll(voxels, shift_y, axis=1)

    return voxels, shape_type


def render_image_from_voxels(voxels, image_size=128):
    """
    Render 2D image from voxel grid using projection.

    Args:
        voxels: voxel grid of shape (D, H, W)
        image_size: output image dimension

    Returns:
        2D image array
    """
    # Project from random angle (simple: use z-axis projection)
    projection = render_voxel_projection(voxels, axis='z')

    # Resize to desired image size
    projection_normalized = normalize_image(projection) * 255
    img = Image.fromarray(projection_normalized.astype(np.uint8))
    img = img.resize((image_size, image_size), Image.BILINEAR)

    # Convert back to normalized numpy array
    img_array = np.array(img) / 255.0

    return img_array


def generate_dataset(num_samples, output_dir, voxel_size=32, image_size=128, split='train'):
    """
    Generate dataset of shape images and voxel grids.

    Args:
        num_samples: number of samples to generate
        output_dir: directory to save dataset
        voxel_size: voxel grid dimension
        image_size: image dimension
        split: 'train' or 'test'
    """
    os.makedirs(output_dir, exist_ok=True)

    images_dir = os.path.join(output_dir, split, 'images')
    voxels_dir = os.path.join(output_dir, split, 'voxels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(voxels_dir, exist_ok=True)

    dataset_info = {
        'num_samples': num_samples,
        'voxel_size': voxel_size,
        'image_size': image_size,
        'samples': []
    }

    print(f"Generating {num_samples} {split} samples...")

    for i in tqdm(range(num_samples)):
        # Generate random shape
        voxels, shape_type = generate_random_shape(voxel_size)

        # Render image
        image = render_image_from_voxels(voxels, image_size)

        # Save image
        image_path = os.path.join(images_dir, f'{i:05d}.png')
        Image.fromarray((image * 255).astype(np.uint8)).save(image_path)

        # Save voxels
        voxels_path = os.path.join(voxels_dir, f'{i:05d}.npy')
        np.save(voxels_path, voxels)

        # Record metadata
        dataset_info['samples'].append({
            'id': i,
            'shape_type': shape_type,
            'image_path': image_path,
            'voxels_path': voxels_path
        })

    # Save dataset info
    info_path = os.path.join(output_dir, split, 'dataset_info.pkl')
    with open(info_path, 'wb') as f:
        pickle.dump(dataset_info, f)

    print(f"Dataset saved to {output_dir}/{split}")
    print(f"  - Images: {images_dir}")
    print(f"  - Voxels: {voxels_dir}")
    print(f"  - Metadata: {info_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic 3D reconstruction dataset')
    parser.add_argument('--num_train', type=int, default=1000, help='Number of training samples')
    parser.add_argument('--num_test', type=int, default=200, help='Number of test samples')
    parser.add_argument('--voxel_size', type=int, default=32, help='Voxel grid dimension')
    parser.add_argument('--image_size', type=int, default=128, help='Image dimension')
    parser.add_argument('--output_dir', type=str, default='data', help='Output directory')

    args = parser.parse_args()

    # Generate training set
    generate_dataset(
        num_samples=args.num_train,
        output_dir=args.output_dir,
        voxel_size=args.voxel_size,
        image_size=args.image_size,
        split='train'
    )

    # Generate test set
    generate_dataset(
        num_samples=args.num_test,
        output_dir=args.output_dir,
        voxel_size=args.voxel_size,
        image_size=args.image_size,
        split='test'
    )

    print("\nDataset generation complete!")


if __name__ == '__main__':
    main()
