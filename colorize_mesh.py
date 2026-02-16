"""
Add color to reconstructed meshes based on input image.
"""
import numpy as np
import trimesh
from PIL import Image
import argparse


def colorize_mesh_from_image(mesh_path, image_path, output_path, method='average'):
    """
    Add color to mesh based on input image.

    Args:
        mesh_path: path to .obj mesh file
        image_path: path to input image
        output_path: path to save colored mesh
        method: 'average', 'project', or 'uniform'
    """
    # Load mesh
    mesh = trimesh.load(mesh_path)
    print(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    # Load image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    print(f"Loaded image: {image.size}")

    if method == 'average':
        # Simple: use average color of image
        avg_color = image_array.mean(axis=(0, 1)).astype(np.uint8)
        vertex_colors = np.tile(avg_color, (len(mesh.vertices), 1))
        print(f"Using average color: RGB{tuple(avg_color)}")

    elif method == 'dominant':
        # Use most common color regions
        from collections import Counter
        pixels = image_array.reshape(-1, 3)
        # Quantize colors to reduce variations
        quantized = (pixels // 32) * 32
        color_counts = Counter(map(tuple, quantized))
        dominant_color = np.array(color_counts.most_common(1)[0][0])
        vertex_colors = np.tile(dominant_color, (len(mesh.vertices), 1))
        print(f"Using dominant color: RGB{tuple(dominant_color)}")

    elif method == 'project':
        # Project vertices to image and sample colors
        vertex_colors = project_colors_from_image(mesh, image_array)
        print("Projected colors from image to mesh")

    elif method == 'gradient':
        # Create a height-based color gradient
        vertex_colors = create_height_gradient(mesh)
        print("Created height-based color gradient")

    else:  # uniform
        # Use a nice default color (brownish for chairs)
        default_color = np.array([139, 90, 60])  # Brown
        vertex_colors = np.tile(default_color, (len(mesh.vertices), 1))
        print(f"Using uniform color: RGB{tuple(default_color)}")

    # Apply colors to mesh
    mesh.visual.vertex_colors = vertex_colors

    # Export with colors
    mesh.export(output_path)
    print(f"\nColored mesh saved to: {output_path}")
    print("View with colors at: https://3dviewer.net/")

    return mesh


def project_colors_from_image(mesh, image_array):
    """
    Project mesh vertices onto image plane and sample colors.
    """
    vertices = mesh.vertices.copy()

    # Normalize vertices to image space
    # Center the mesh
    vertices -= vertices.mean(axis=0)

    # Project to 2D (orthographic projection, front view)
    vertices_2d = vertices[:, [0, 2]]  # X and Z

    # Normalize to [0, 1]
    v_min = vertices_2d.min(axis=0)
    v_max = vertices_2d.max(axis=0)
    v_range = v_max - v_min
    v_range[v_range == 0] = 1  # Avoid division by zero

    vertices_2d_norm = (vertices_2d - v_min) / v_range

    # Map to image coordinates
    img_h, img_w = image_array.shape[:2]

    # Add some margin
    margin = 0.1
    vertices_2d_norm = vertices_2d_norm * (1 - 2 * margin) + margin

    x_coords = (vertices_2d_norm[:, 0] * (img_w - 1)).astype(int)
    y_coords = ((1 - vertices_2d_norm[:, 1]) * (img_h - 1)).astype(int)  # Flip Y

    # Clamp to image bounds
    x_coords = np.clip(x_coords, 0, img_w - 1)
    y_coords = np.clip(y_coords, 0, img_h - 1)

    # Sample colors
    vertex_colors = image_array[y_coords, x_coords]

    return vertex_colors


def create_height_gradient(mesh, color1=None, color2=None):
    """
    Create a color gradient based on vertex height.
    """
    if color1 is None:
        color1 = np.array([100, 60, 40])  # Dark brown
    if color2 is None:
        color2 = np.array([200, 150, 100])  # Light brown

    vertices = mesh.vertices
    z_values = vertices[:, 2]

    # Normalize heights to [0, 1]
    z_min, z_max = z_values.min(), z_values.max()
    if z_max - z_min > 0:
        z_norm = (z_values - z_min) / (z_max - z_min)
    else:
        z_norm = np.zeros_like(z_values)

    # Interpolate colors
    vertex_colors = np.outer(1 - z_norm, color1) + np.outer(z_norm, color2)

    return vertex_colors.astype(np.uint8)


def apply_texture_from_image(mesh_path, image_path, output_path):
    """
    Apply texture map to mesh (more advanced).
    """
    mesh = trimesh.load(mesh_path)

    # Load image as texture
    texture_image = Image.open(image_path)

    # Create UV coordinates (simple cylindrical mapping)
    vertices = mesh.vertices.copy()
    vertices -= vertices.mean(axis=0)

    # Cylindrical projection
    angles = np.arctan2(vertices[:, 0], vertices[:, 1])
    heights = vertices[:, 2]

    # Normalize to [0, 1]
    u = (angles + np.pi) / (2 * np.pi)
    v = (heights - heights.min()) / (heights.max() - heights.min() + 1e-8)

    uv = np.column_stack([u, v])

    # Create texture material
    material = trimesh.visual.texture.SimpleMaterial(image=texture_image)
    texture = trimesh.visual.TextureVisuals(uv=uv, image=texture_image, material=material)

    mesh.visual = texture

    mesh.export(output_path)
    print(f"Textured mesh saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Add color to 3D mesh from image')
    parser.add_argument('--mesh', type=str, required=True, help='Input .obj mesh file')
    parser.add_argument('--image', type=str, required=True, help='Input image for colors')
    parser.add_argument('--output', type=str, required=True, help='Output colored mesh file')
    parser.add_argument('--method', type=str, default='average',
                       choices=['average', 'dominant', 'project', 'gradient', 'uniform', 'texture'],
                       help='Colorization method')

    args = parser.parse_args()

    print("=" * 60)
    print("MESH COLORIZATION")
    print("=" * 60)
    print()

    if args.method == 'texture':
        apply_texture_from_image(args.mesh, args.image, args.output)
    else:
        colorize_mesh_from_image(args.mesh, args.image, args.output, method=args.method)

    print()
    print("Done! View your colored mesh at:")
    print("  https://3dviewer.net/")
    print()


if __name__ == '__main__':
    main()
