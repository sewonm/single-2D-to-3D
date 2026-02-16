# Single-Image 3D Reconstruction

Neural network-based reconstruction of 3D geometry from a single 2D image using voxel representations and CNNs.

## Overview

This project learns a mapping:

2D Image (128×128 silhouette)
        ↓
2D CNN Encoder → Latent Vector (512D)
        ↓
3D CNN Decoder → Voxel Grid (32³)
        ↓
Marching Cubes → 3D Mesh (.obj)

- Input: Single grayscale silhouette image  
- Output: 3D mesh (.obj)  
- Representation: 32×32×32 voxel occupancy grid  
- Loss: Binary Cross-Entropy  

## Architecture

- Encoder: 2D convolutional network (5 layers)
- Latent space: 512-dimensional embedding
- Decoder: 3D transpose convolution network
- ~18M trainable parameters

## Pipeline

1. Convert .obj models → voxel grids + rendered silhouettes  
2. Train CNN to map image → voxel occupancy  
3. Extract mesh using Marching Cubes  

## Datasets

- ModelNet10  
- ShapeNet  
- Custom .obj files  

## Limitations

- Trained on silhouettes (not full RGB photos)
- Single-view reconstruction
- Geometry only (no texture prediction)
- Resolution limited to 32³ voxels

## Tech Stack

- PyTorch  
- NumPy  
- scikit-image (Marching Cubes)  
- trimesh  
