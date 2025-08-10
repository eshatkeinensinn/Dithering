from PIL import Image
import numpy as np

def ordered_dithering_2x2_bw(image):
    """Apply ordered dithering 2 color to a greyscale image."""
    # Define the Bayer matrix (normalized to 0-1)
    bayer_matrix = np.array([[0, 128], [192, 64]], dtype=np.float32) / 255.0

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