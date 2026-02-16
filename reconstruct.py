"""
Inference script for 3D reconstruction from single image.
"""
import torch
import numpy as np
from PIL import Image
import argparse
import os

from model import VoxelReconstructionCNN
from utils import voxel_to_mesh, visualize_voxels, normalize_image


def load_model(checkpoint_path, voxel_size=32, latent_dim=512, device='cpu'):
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: path to model checkpoint
        voxel_size: voxel grid dimension
        latent_dim: latent dimension
        device: torch device

    Returns:
        loaded model
    """
    model = VoxelReconstructionCNN(voxel_size=voxel_size, latent_dim=latent_dim)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded from {checkpoint_path}")
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'loss' in checkpoint:
        print(f"  Loss: {checkpoint['loss']:.4f}")

    return model


def preprocess_image(image_path, target_size=128):
    """
    Load and preprocess image for model input.

    Args:
        image_path: path to input image
        target_size: target image size

    Returns:
        preprocessed image tensor
    """
    # Load image
    image = Image.open(image_path).convert('L')  # Convert to grayscale

    # Resize
    image = image.resize((target_size, target_size), Image.BILINEAR)

    # Convert to numpy and normalize
    image_array = np.array(image).astype(np.float32) / 255.0

    # Convert to torch tensor and add batch/channel dimensions
    image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)

    return image_tensor


def reconstruct_from_image(image_path, model, device='cpu', threshold=0.5):
    """
    Reconstruct 3D voxel grid from single image.

    Args:
        image_path: path to input image
        model: trained reconstruction model
        device: torch device
        threshold: occupancy threshold for voxel extraction

    Returns:
        voxel grid as numpy array
    """
    # Preprocess image
    image_tensor = preprocess_image(image_path).to(device)

    # Run inference
    with torch.no_grad():
        voxel_output = model(image_tensor)

    # Convert to numpy
    voxel_grid = voxel_output.cpu().numpy()[0, 0]  # Remove batch and channel dims

    return voxel_grid


def reconstruct_and_save(image_path, model_path, output_path,
                        voxel_size=32, threshold=0.5, visualize=False):
    """
    Complete pipeline: image -> voxels -> mesh -> save.

    Args:
        image_path: input image path
        model_path: trained model checkpoint path
        output_path: output mesh file path (.obj, .stl, etc.)
        voxel_size: voxel grid dimension
        threshold: occupancy threshold
        visualize: whether to visualize voxels
    """
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print("\nLoading model...")
    model = load_model(model_path, voxel_size=voxel_size, device=device)

    # Reconstruct voxels
    print(f"\nReconstructing from image: {image_path}")
    voxel_grid = reconstruct_from_image(image_path, model, device, threshold)

    print(f"Voxel grid shape: {voxel_grid.shape}")
    print(f"Occupancy range: [{voxel_grid.min():.3f}, {voxel_grid.max():.3f}]")
    print(f"Occupied voxels (>{threshold}): {(voxel_grid > threshold).sum()}")

    # Visualize voxels if requested
    if visualize:
        print("\nVisualizing voxels...")
        visualize_voxels(voxel_grid, threshold=threshold)

    # Extract mesh using Marching Cubes
    print(f"\nExtracting mesh with threshold={threshold}...")
    mesh = voxel_to_mesh(voxel_grid, threshold=threshold)

    if mesh is None:
        print("ERROR: Failed to extract mesh. Try adjusting the threshold.")
        return None

    print(f"Mesh extracted:")
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Faces: {len(mesh.faces)}")

    # Save mesh
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    mesh.export(output_path)
    print(f"\nMesh saved to: {output_path}")

    # Also save raw voxels
    voxel_output_path = output_path.replace('.obj', '_voxels.npy')
    np.save(voxel_output_path, voxel_grid)
    print(f"Voxels saved to: {voxel_output_path}")

    return mesh


def main():
    parser = argparse.ArgumentParser(description='Reconstruct 3D model from single image')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Model checkpoint path')
    parser.add_argument('--output', type=str, default='outputs/reconstruction.obj',
                       help='Output mesh file path')
    parser.add_argument('--voxel_size', type=int, default=32, help='Voxel grid dimension')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Occupancy threshold for mesh extraction')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize voxel grid')

    args = parser.parse_args()

    # Check if image exists
    if not os.path.exists(args.image):
        print(f"ERROR: Image not found: {args.image}")
        return

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        print("Please train a model first using train.py")
        return

    # Reconstruct
    reconstruct_and_save(
        image_path=args.image,
        model_path=args.model,
        output_path=args.output,
        voxel_size=args.voxel_size,
        threshold=args.threshold,
        visualize=args.visualize
    )

    print("\nReconstruction complete!")


if __name__ == '__main__':
    main()
