"""
Preprocess images for better reconstruction results.
"""
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import argparse


def preprocess_for_reconstruction(input_path, output_path, method='auto'):
    """
    Preprocess image for better 3D reconstruction.

    Args:
        input_path: input image path
        output_path: output preprocessed image path
        method: 'auto', 'edge', 'silhouette', 'enhance'
    """
    # Load image
    img = Image.open(input_path).convert('RGB')
    print(f"Loaded image: {img.size}")

    if method == 'auto' or method == 'enhance':
        # Enhance contrast and sharpness
        img = enhance_image(img)

    if method == 'edge':
        # Convert to edge detection
        img = create_edge_image(img)

    if method == 'silhouette':
        # Create silhouette (works best with white background)
        img = create_silhouette(img)

    if method == 'center':
        # Just center and crop
        img = center_and_crop(img)

    # Always resize to 128x128 for model
    img = img.resize((128, 128), Image.LANCZOS)

    # Save
    img.save(output_path)
    print(f"Preprocessed image saved: {output_path}")
    print(f"Output size: {img.size}")

    return img


def enhance_image(img):
    """Enhance contrast and sharpness."""
    # Increase contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    # Increase sharpness
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5)

    print("Enhanced contrast and sharpness")
    return img


def create_edge_image(img):
    """Create edge-detected version."""
    from PIL import ImageFilter

    # Convert to grayscale
    img_gray = img.convert('L')

    # Find edges
    edges = img_gray.filter(ImageFilter.FIND_EDGES)

    # Enhance edges
    edges = ImageOps.autocontrast(edges)

    # Invert (white background, black edges)
    edges = ImageOps.invert(edges)

    print("Created edge image")
    return edges.convert('RGB')


def create_silhouette(img):
    """Create silhouette from image with white background."""
    # Convert to grayscale
    img_gray = img.convert('L')

    # Threshold to create binary silhouette
    # Pixels darker than threshold become black, others white
    threshold = 200
    img_array = np.array(img_gray)

    # Create mask (object = black, background = white)
    mask = img_array < threshold

    # Create silhouette image
    silhouette = np.ones_like(img_array) * 255
    silhouette[mask] = 0

    # Invert so object is white, background is black
    silhouette = 255 - silhouette

    img_silhouette = Image.fromarray(silhouette.astype(np.uint8))

    print("Created silhouette")
    return img_silhouette.convert('RGB')


def center_and_crop(img):
    """Center object and crop to square."""
    width, height = img.size

    # Make square by cropping to center
    size = min(width, height)
    left = (width - size) // 2
    top = (height - size) // 2

    img_cropped = img.crop((left, top, left + size, top + size))

    print("Centered and cropped to square")
    return img_cropped


def remove_background_simple(img):
    """Simple background removal for white backgrounds."""
    # Convert to numpy array
    img_array = np.array(img)

    # Create mask for white/light pixels (background)
    # Pixels close to white become transparent/removed
    white_threshold = 200
    is_background = np.all(img_array > white_threshold, axis=2)

    # Create RGBA image
    img_rgba = np.zeros((img_array.shape[0], img_array.shape[1], 4), dtype=np.uint8)
    img_rgba[:, :, :3] = img_array
    img_rgba[:, :, 3] = (~is_background * 255).astype(np.uint8)  # Alpha channel

    img_no_bg = Image.fromarray(img_rgba, 'RGBA')

    print("Removed white background")
    return img_no_bg


def main():
    parser = argparse.ArgumentParser(description='Preprocess images for 3D reconstruction')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, required=True, help='Output image path')
    parser.add_argument('--method', type=str, default='auto',
                       choices=['auto', 'enhance', 'edge', 'silhouette', 'center'],
                       help='Preprocessing method')

    args = parser.parse_args()

    print("=" * 60)
    print("IMAGE PREPROCESSING")
    print("=" * 60)
    print()

    preprocess_for_reconstruction(args.input, args.output, method=args.method)

    print()
    print("Now reconstruct with preprocessed image:")
    print(f"  python src/reconstruct_colored.py --image {args.output} --output result.obj")
    print()


if __name__ == '__main__':
    main()
