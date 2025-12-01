"""
Compatibility wrapper for deprecated scipy.misc functions.
scipy.misc.imread, imresize, and imsave were removed in scipy 1.3.0.
This module provides drop-in replacements using PIL and imageio.
"""
import numpy as np
from PIL import Image
import imageio.v2 as imageio

def imread(name, mode=None):
    """
    Read an image from a file as an array.
    Replacement for scipy.misc.imread (removed in scipy 1.3.0).
    """
    return imageio.imread(name)

def imsave(name, arr):
    """
    Save an array as an image.
    Replacement for scipy.misc.imsave (removed in scipy 1.3.0).
    """
    return imageio.imwrite(name, arr)

def imresize(arr, size, interp='bilinear'):
    """
    Resize an image.
    Replacement for scipy.misc.imresize (removed in scipy 1.3.0).
    
    Parameters:
    -----------
    arr : ndarray
        The array to resize
    size : tuple or float
        Output size (height, width) or scaling factor
    interp : str
        Interpolation method: 'bilinear', 'nearest', 'bicubic', 'lanczos'
    
    Returns:
    --------
    ndarray : Resized image
    """
    img = Image.fromarray(arr)
    
    # Map interpolation methods
    interp_map = {
        'nearest': Image.NEAREST,
        'bilinear': Image.BILINEAR,
        'bicubic': Image.BICUBIC,
        'lanczos': Image.LANCZOS
    }
    
    # Handle size specification
    if isinstance(size, (tuple, list)):
        # Size is (height, width)
        new_size = (size[1], size[0])  # PIL uses (width, height)
    elif isinstance(size, (int, float)):
        # Size is a percentage (matching scipy.misc.imresize behavior)
        # scipy.misc.imresize treats float/int as percentage of original size
        # e.g., 50 means 50% of original, 200 means 200% of original
        scale = size / 100.0
        new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
    else:
        raise ValueError("Size must be tuple, list, int, or float")
    
    resample = interp_map.get(interp, Image.BILINEAR)
    img_resized = img.resize(new_size, resample=resample)
    
    return np.array(img_resized)
