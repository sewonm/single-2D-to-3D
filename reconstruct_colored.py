"""
Complete pipeline: Image → 3D Mesh with Colors
"""
import argparse
import os
import sys

from reconstruct import reconstruct_and_save
from colorize_mesh import colorize_mesh_from_image


def reconstruct_with_color(image_path, model_path, output_path,
                           voxel_size=32, threshold=0.3,
                           color_method='project'):
    """
    Complete pipeline: reconstruct 3D mesh and add colors.

    Args:
        image_path: input image path
        model_path: trained model checkpoint
        output_path: output colored mesh path
        voxel_size: voxel grid dimension
        threshold: occupancy threshold
        color_method: colorization method ('average', 'project', 'gradient', etc.)
    """
    print("=" * 70)
    print("COLORED 3D RECONSTRUCTION PIPELINE")
    print("=" * 70)
    print()

    # Step 1: Reconstruct geometry
    print("STEP 1: Reconstructing 3D Geometry")
    print("-" * 70)

    # Create temporary uncolored mesh path
    temp_mesh_path = output_path.replace('.obj', '_temp.obj')

    reconstruct_and_save(
        image_path=image_path,
        model_path=model_path,
        output_path=temp_mesh_path,
        voxel_size=voxel_size,
        threshold=threshold,
        visualize=False
    )

    if not os.path.exists(temp_mesh_path):
        print("\nERROR: Geometry reconstruction failed!")
        return None

    print()
    print("STEP 2: Adding Colors from Image")
    print("-" * 70)

    # Step 2: Add colors
    colored_mesh = colorize_mesh_from_image(
        mesh_path=temp_mesh_path,
        image_path=image_path,
        output_path=output_path,
        method=color_method
    )

    # Clean up temporary file
    if os.path.exists(temp_mesh_path):
        os.remove(temp_mesh_path)

    print()
    print("=" * 70)
    print("SUCCESS! Colored 3D Model Created")
    print("=" * 70)
    print(f"\nOutput: {output_path}")
    print("\nView your colored 3D model:")
    print("  1. Go to https://3dviewer.net/")
    print("  2. Drag and drop your .obj file")
    print("  3. Enjoy your colored 3D reconstruction!")
    print()

    return colored_mesh


def main():
    parser = argparse.ArgumentParser(
        description='Reconstruct 3D model with colors from single image',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic reconstruction with colors
  python src/reconstruct_colored.py --image chair.jpg --output chair_colored.obj

  # Try different color methods
  python src/reconstruct_colored.py --image chair.jpg --output chair1.obj --color_method average
  python src/reconstruct_colored.py --image chair.jpg --output chair2.obj --color_method project
  python src/reconstruct_colored.py --image chair.jpg --output chair3.obj --color_method gradient

  # Adjust threshold for better geometry
  python src/reconstruct_colored.py --image chair.jpg --output chair.obj --threshold 0.4

Color Methods:
  average   - Use average color of entire image (fast, uniform)
  dominant  - Use most common color in image
  project   - Project image colors onto mesh (best for realistic colors)
  gradient  - Height-based color gradient (artistic)
  uniform   - Use default brown color for furniture
        """
    )

    parser.add_argument('--image', type=str, required=True,
                       help='Input image path (any chair photo)')
    parser.add_argument('--output', type=str, default='outputs/colored_reconstruction.obj',
                       help='Output colored mesh path')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Trained model checkpoint')
    parser.add_argument('--threshold', type=float, default=0.3,
                       help='Occupancy threshold (0.2-0.4 recommended)')
    parser.add_argument('--voxel_size', type=int, default=32,
                       help='Voxel grid dimension')
    parser.add_argument('--color_method', type=str, default='project',
                       choices=['average', 'dominant', 'project', 'gradient', 'uniform'],
                       help='Colorization method')

    args = parser.parse_args()

    # Check if image exists
    if not os.path.exists(args.image):
        print(f"ERROR: Image not found: {args.image}")
        sys.exit(1)

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        print("Please train a model first:")
        print("  ./train_on_chairs.sh")
        sys.exit(1)

    # Create output directory
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)

    # Run reconstruction with colors
    reconstruct_with_color(
        image_path=args.image,
        model_path=args.model,
        output_path=args.output,
        voxel_size=args.voxel_size,
        threshold=args.threshold,
        color_method=args.color_method
    )


if __name__ == '__main__':
    main()
