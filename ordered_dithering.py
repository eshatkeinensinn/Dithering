from PIL import Image
import numpy as np

def ordered_dithering_2x2_bw(image):
    """Apply ordered dithering 2 color to a greyscale image."""
    # Define the Bayer matrix (normalized to 0-1)
    bayer_matrix = np.array([[0, 128], [145, 64]], dtype=np.float32) / 255.0

    # Get the image data as a numpy array and normalize to 0-1
    image_data = np.array(image, dtype=np.float32) / 255.0

    # Apply the dithering
    dithered = np.zeros_like(image_data)
    for y in range(image_data.shape[0]):
        for x in range(image_data.shape[1]):
            # Get the normalized pixel value (0-1)
            pixel = image_data[y, x]
            # Get the normalized threshold from the Bayer matrix (0-1)
            threshold = bayer_matrix[y % 2, x % 2]
            # Apply the threshold
            dithered[y, x] = 1.0 if pixel > threshold else 0.0

    # Convert back to 0-255 range for image output
    dithered_uint8 = (dithered * 255).astype(np.uint8)
    return Image.fromarray(dithered_uint8) 


def ordered_dithering_4x4_bw(image):
    """Apply ordered dithering 4 color to a greyscale image."""
    bayer_matrix = np.array([[0, 8, 2, 10],
                             [12, 4, 14, 6],
                             [3, 11, 1, 9],
                             [15, 7, 13, 5]], dtype=np.float32) / 16.0
    
    image_data = np.array(image, dtype=np.float32) / 255.0

    dithered = np.zeros_like(image_data)
    for y in range(image_data.shape[0]):
        for x in range(image_data.shape[1]):
            pixel = image_data[y, x]
            threshold = bayer_matrix[y % 4, x % 4]
            dithered[y, x] = 1.0 if pixel > threshold else 0.0
    dithered_uint8 = (dithered * 255).astype(np.uint8)
    return Image.fromarray(dithered_uint8)

def floyed_steinberg_dithering(image):
    """Apply Floyd-Steinberg dithering to a greyscale image."""
    image = image.convert("L")
    image_data = np.array(image, dtype=np.float32) / 255.0

    # Create an output image
    dithered = np.zeros_like(image_data)

    for y in range(image_data.shape[0]):
        for x in range(image_data.shape[1]):
            pixel = image_data[y, x]
            # Apply Floyd-Steinberg dithering
            if pixel > 0.5:
                dithered[y, x] = 1.0
                error = pixel - 1.0
            else:
                dithered[y, x] = 0.0
                error = pixel

            # Distribute the error to neighboring pixels
            if x + 1 < image_data.shape[1]:
                image_data[y, x + 1] += error * 7 / 16
            if y + 1 < image_data.shape[0]:
                if x - 1 >= 0:
                    image_data[y + 1, x - 1] += error * 3 / 16
                image_data[y + 1, x] += error * 5 / 16
    dithered_uint8 = (dithered * 255).astype(np.uint8)
    return Image.fromarray(dithered_uint8)

def floyed_steinberg_dithering_4_colors(image):
    """Apply Floyd-Steinberg dithering to a greyscale image with 4 colors."""
    image = image.convert("L")
    image_data = np.array(image, dtype=np.float32) / 255.0

    # Define 4 color levels (normalized 0-1)
    color_levels = np.array([0.0, 1/3, 2/3, 1.0])  # [0, 85, 170, 255] when converted back
    
    # Create an output image
    dithered = np.zeros_like(image_data)

    for y in range(image_data.shape[0]):
        for x in range(image_data.shape[1]):
            pixel = image_data[y, x]
            
            # Find the closest color level
            distances = np.abs(color_levels - pixel)
            closest_index = np.argmin(distances)
            closest_color = color_levels[closest_index]
            
            # Set the dithered pixel to the closest color
            dithered[y, x] = closest_color
            
            # Calculate the error
            error = pixel - closest_color

            # Distribute the error to neighboring pixels using Floyd-Steinberg weights
            if x + 1 < image_data.shape[1]:
                image_data[y, x + 1] += error * 7 / 16
            if y + 1 < image_data.shape[0]:
                if x - 1 >= 0:
                    image_data[y + 1, x - 1] += error * 3 / 16
                image_data[y + 1, x] += error * 5 / 16
                if x + 1 < image_data.shape[1]:
                    image_data[y + 1, x + 1] += error * 1 / 16

    # Convert back to 0-255 range
    dithered_uint8 = (dithered * 255).astype(np.uint8)
    return Image.fromarray(dithered_uint8)
