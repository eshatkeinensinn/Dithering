#import jpg
from PIL import Image
import numpy as np
from ordered_dithering import ordered_dithering_2x2_bw, ordered_dithering_4x4_bw, floyed_steinberg_dithering, floyed_steinberg_dithering_4_colors
from importlib import import_module

# Import everything from a module (not recommended for production code)
module = import_module("ordered_dithering")
globals().update({k: getattr(module, k) for k in dir(module) if not k.startswith("_")})

def image_to_greyscale(image):
    """Convert an image to greyscale."""
    image = image.convert("L")
    return image

def apply_threshold(image, threshold_value=150):
    """Apply thresholding: set all values above threshold to white (255)."""
    thresholded_image = image.point(lambda x: 255 if x > threshold_value else x)
    print(f"Applied threshold: values > {threshold_value} set to white (255)")

    return thresholded_image

def remap_color_spectrum(image, new_min=0, new_max=255):
    """Remap the existing color spectrum to a new range (new_min to new_max)."""
    """White (255) values are ignored and kept as white."""
    # Convert image to numpy array for easier processing
    img_array = np.array(image)
    
    # Find current min and max values in the image
    current_min = np.min(img_array)  # Minimum value in the image

    # Max Value ignoring white pixel (255)
    non_white_mask = img_array != 255  # Mask for all non-white pixels
    non_white_pixels = img_array[non_white_mask]
    current_max = np.max(non_white_pixels) # Maximum value ignoring white pixels

    arr = np.array(image, dtype=np.float32)

    # Clamping auf Quellbereich
    arr = np.clip(arr, current_min, current_max)

    # Lineare Transformation auf Zielbereich
    arr = (arr - current_min) / (current_max - current_min) * (new_max - new_min) + new_min

    # Rückumwandeln in uint8
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode="L")

filename = "image0werwer14.jpg"

with Image.open(filename) as image:
    width, height = image.size
    print(f"Image dimensions: {width}x{height}")


    # Resize image (example: resize to 900x1200)
    new_size = (300, 400)
    image = image.resize(new_size, Image.Resampling.LANCZOS)

    #convert image to greyscale
    image = image_to_greyscale(image)

    # Apply thresholding using the function
    threshold_value = 152  # Grenzwert (0-255)
    image = apply_threshold(image, threshold_value)

    # Remap color spectrum to new range
    image = remap_color_spectrum(image, new_min=0, new_max=255)

    #ordered dithering
    image = floyed_steinberg_dithering_4_colors(image)

    #save greyscale image
    greyscale_filename = "greyscale13_" + filename
    image.save(greyscale_filename)
    print(f"Greyscale image saved as: {greyscale_filename}")

