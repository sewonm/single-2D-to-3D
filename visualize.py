"""
Visualization utilities for 3D reconstruction results.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import trimesh
import argparse
import os


def visualize_reconstruction_comparison(image_path, voxel_path, mesh_path, save_path=None):
    """
    Visualize input image, voxels, and reconstructed mesh side by side.

    Args:
        image_path: path to input image
        voxel_path: path to voxel .npy file
        mesh_path: path to mesh file
        save_path: optional path to save figure
    """
    fig = plt.figure(figsize=(15, 5))

    # 1. Input image
    ax1 = fig.add_subplot(131)
    image = plt.imread(image_path)
    ax1.imshow(image, cmap='gray')
    ax1.set_title('Input Image')
    ax1.axis('off')

    # 2. Voxel visualization
    ax2 = fig.add_subplot(132, projection='3d')
    voxels = np.load(voxel_path)
    occupied = np.where(voxels > 0.5)

    ax2.scatter(occupied[0], occupied[1], occupied[2],
               c='blue', marker='s', s=5, alpha=0.5)
    ax2.set_title('Voxel Grid')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')

    # 3. Mesh visualization
    ax3 = fig.add_subplot(133, projection='3d')
    mesh = trimesh.load(mesh_path)

    # Plot mesh vertices
    vertices = mesh.vertices
    ax3.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                     triangles=mesh.faces, cmap='viridis', alpha=0.8)
    ax3.set_title('Reconstructed Mesh')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()


def visualize_mesh_3d(mesh_path, save_path=None):
    """
    Create a 3D visualization of a mesh from multiple angles.

    Args:
        mesh_path: path to mesh file
        save_path: optional path to save figure
    """
    mesh = trimesh.load(mesh_path)
    vertices = mesh.vertices
    faces = mesh.faces

    fig = plt.figure(figsize=(15, 5))

    # Three views: front, side, top
    angles = [
        (30, 45, 'Perspective View'),
        (0, 0, 'Front View'),
        (90, 0, 'Top View')
    ]

    for idx, (elev, azim, title) in enumerate(angles):
        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

        ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                       triangles=faces, cmap='viridis', alpha=0.8,
                       edgecolor='none')

        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=elev, azim=azim)

        # Equal aspect ratio
        max_range = np.array([
            vertices[:, 0].max() - vertices[:, 0].min(),
            vertices[:, 1].max() - vertices[:, 1].min(),
            vertices[:, 2].max() - vertices[:, 2].min()
        ]).max() / 2.0

        mid_x = (vertices[:, 0].max() + vertices[:, 0].min()) * 0.5
        mid_y = (vertices[:, 1].max() + vertices[:, 1].min()) * 0.5
        mid_z = (vertices[:, 2].max() + vertices[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Mesh visualization saved to: {save_path}")
    else:
        plt.show()


def visualize_dataset_samples(data_dir, split='train', num_samples=5):
    """
    Visualize random samples from dataset.

    Args:
        data_dir: root data directory
        split: 'train' or 'test'
        num_samples: number of samples to visualize
    """
    import pickle

    # Load dataset info
    info_path = os.path.join(data_dir, split, 'dataset_info.pkl')
    with open(info_path, 'rb') as f:
        dataset_info = pickle.load(f)

    samples = dataset_info['samples']
    indices = np.random.choice(len(samples), size=min(num_samples, len(samples)), replace=False)

    fig = plt.figure(figsize=(15, num_samples * 3))

    for i, idx in enumerate(indices):
        sample = samples[idx]

        # Load image
        image = plt.imread(sample['image_path'])

        # Load voxels
        voxels = np.load(sample['voxels_path'])
        occupied = np.where(voxels > 0.5)

        # Plot image
        ax1 = fig.add_subplot(num_samples, 2, i * 2 + 1)
        ax1.imshow(image, cmap='gray')
        ax1.set_title(f"Image {idx} ({sample['shape_type']})")
        ax1.axis('off')

        # Plot voxels
        ax2 = fig.add_subplot(num_samples, 2, i * 2 + 2, projection='3d')
        ax2.scatter(occupied[0], occupied[1], occupied[2],
                   c='blue', marker='s', s=5, alpha=0.5)
        ax2.set_title(f"Voxels {idx}")
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize reconstruction results')
    parser.add_argument('--mode', type=str, choices=['comparison', 'mesh', 'dataset'],
                       default='comparison', help='Visualization mode')
    parser.add_argument('--image', type=str, help='Input image path')
    parser.add_argument('--voxels', type=str, help='Voxel .npy file path')
    parser.add_argument('--mesh', type=str, help='Mesh file path')
    parser.add_argument('--output', type=str, help='Output figure path')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory for dataset mode')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'],
                       help='Dataset split to visualize')

    args = parser.parse_args()

    if args.mode == 'comparison':
        if not all([args.image, args.voxels, args.mesh]):
            print("ERROR: comparison mode requires --image, --voxels, and --mesh")
            return
        visualize_reconstruction_comparison(args.image, args.voxels, args.mesh, args.output)

    elif args.mode == 'mesh':
        if not args.mesh:
            print("ERROR: mesh mode requires --mesh")
            return
        visualize_mesh_3d(args.mesh, args.output)

    elif args.mode == 'dataset':
        visualize_dataset_samples(args.data_dir, args.split)


if __name__ == '__main__':
    main()
