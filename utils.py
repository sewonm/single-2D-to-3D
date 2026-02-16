"""
Utility functions for 3D reconstruction
"""
import numpy as np
import trimesh
from skimage import measure
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def voxel_to_mesh(voxel_grid, threshold=0.5):
    """
    Convert voxel grid to mesh using Marching Cubes algorithm.

    Args:
        voxel_grid: numpy array of shape (D, H, W) with occupancy values
        threshold: isosurface threshold for Marching Cubes

    Returns:
        trimesh.Trimesh object
    """
    # Apply Marching Cubes algorithm
    try:
        vertices, faces, normals, _ = measure.marching_cubes(
            voxel_grid,
            level=threshold,
            spacing=(1.0, 1.0, 1.0)
        )

        # Center the mesh
        vertices = vertices - np.array(voxel_grid.shape) / 2.0

        # Create trimesh object
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_normals=normals
        )

        return mesh
    except Exception as e:
        print(f"Marching Cubes failed: {e}")
        return None


def visualize_voxels(voxel_grid, threshold=0.5, title="Voxel Grid"):
    """
    Visualize voxel grid as 3D scatter plot.

    Args:
        voxel_grid: numpy array of shape (D, H, W)
        threshold: threshold for displaying voxels
        title: plot title
    """
    # Get occupied voxel coordinates
    occupied = np.where(voxel_grid > threshold)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(occupied[0], occupied[1], occupied[2],
               c='blue', marker='s', s=10, alpha=0.5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)

    # Set equal aspect ratio
    max_range = np.array([
        occupied[0].max()-occupied[0].min(),
        occupied[1].max()-occupied[1].min(),
        occupied[2].max()-occupied[2].min()
    ]).max() / 2.0

    mid_x = (occupied[0].max()+occupied[0].min()) * 0.5
    mid_y = (occupied[1].max()+occupied[1].min()) * 0.5
    mid_z = (occupied[2].max()+occupied[2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()


def save_voxels_as_obj(voxel_grid, filepath, threshold=0.5):
    """
    Save voxel grid as OBJ file.

    Args:
        voxel_grid: numpy array of shape (D, H, W)
        filepath: output file path
        threshold: occupancy threshold
    """
    mesh = voxel_to_mesh(voxel_grid, threshold)
    if mesh is not None:
        mesh.export(filepath)
        print(f"Mesh saved to {filepath}")
        return True
    return False


def render_voxel_projection(voxel_grid, axis='z'):
    """
    Render a 2D projection of voxel grid.

    Args:
        voxel_grid: numpy array of shape (D, H, W)
        axis: projection axis ('x', 'y', or 'z')

    Returns:
        2D projection image
    """
    if axis == 'x':
        projection = np.max(voxel_grid, axis=0)
    elif axis == 'y':
        projection = np.max(voxel_grid, axis=1)
    else:  # z
        projection = np.max(voxel_grid, axis=2)

    return projection


def create_sphere_voxels(size=32, radius=12):
    """
    Create a voxel grid containing a sphere.

    Args:
        size: voxel grid dimension (size x size x size)
        radius: sphere radius in voxels

    Returns:
        numpy array of shape (size, size, size)
    """
    voxels = np.zeros((size, size, size), dtype=np.float32)
    center = size // 2

    for x in range(size):
        for y in range(size):
            for z in range(size):
                dist = np.sqrt((x - center)**2 + (y - center)**2 + (z - center)**2)
                if dist <= radius:
                    voxels[x, y, z] = 1.0

    return voxels


def create_cube_voxels(size=32, cube_size=20):
    """
    Create a voxel grid containing a cube.

    Args:
        size: voxel grid dimension
        cube_size: cube side length in voxels

    Returns:
        numpy array of shape (size, size, size)
    """
    voxels = np.zeros((size, size, size), dtype=np.float32)
    start = (size - cube_size) // 2
    end = start + cube_size

    voxels[start:end, start:end, start:end] = 1.0

    return voxels


def create_cylinder_voxels(size=32, radius=10, height=24):
    """
    Create a voxel grid containing a cylinder.

    Args:
        size: voxel grid dimension
        radius: cylinder radius in voxels
        height: cylinder height in voxels

    Returns:
        numpy array of shape (size, size, size)
    """
    voxels = np.zeros((size, size, size), dtype=np.float32)
    center = size // 2
    start_z = (size - height) // 2
    end_z = start_z + height

    for x in range(size):
        for y in range(size):
            dist = np.sqrt((x - center)**2 + (y - center)**2)
            if dist <= radius:
                voxels[x, y, start_z:end_z] = 1.0

    return voxels


def normalize_image(image):
    """
    Normalize image to [0, 1] range.

    Args:
        image: numpy array

    Returns:
        normalized image
    """
    img_min = image.min()
    img_max = image.max()

    if img_max - img_min > 0:
        return (image - img_min) / (img_max - img_min)
    return image
