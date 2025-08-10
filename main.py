#import jpg
from PIL import Image
import numpy as np
from ordered_dithering import ordered_dithering_2x2_bw, ordered_dithering_4x4_bw
from importlib import import_module
import ordered_dithering
# Import everything from a module (not recommended for production code)
module = import_module("ordered_dithering")
globals().update({k: getattr(module, k) for k in dir(module) if not k.startswith("_")})

def image_to_greyscale(image):
    """Convert an image to greyscale."""
    image = image.convert("L")
    return image

filename = "image0werwer14.jpg"

with Image.open(filename) as image:
    width, height = image.size
    print(f"Image dimensions: {width}x{height}")


    # Resize image (example: resize to 900x1200)
    new_size = (300, 400)
    image = image.resize(new_size, Image.Resampling.LANCZOS)

    #convert image to greyscale
    image = image_to_greyscale(image)

    #normalize the image
    image = image.point(lambda x: x * 255 // 255)

    #ordered dithering
    image = ordered_dithering_2x2_bw(image)

    #save greyscale image
    greyscale_filename = "greyscale5_" + filename
    image.save(greyscale_filename)
    print(f"Greyscale image saved as: {greyscale_filename}")

