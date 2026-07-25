"""
Image handling utilities: saving uploads to disk and preprocessing images
into the tensor format the model expects.

Preprocessing here MUST mirror training/data_generator.py exactly (same
resize target, same color mode, same EfficientNet preprocess_input call)
or predictions will be silently wrong — the model would be evaluating
inputs from a different distribution than it was trained on.
"""

import uuid
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


def generate_unique_filename(original_filename: str) -> str:
    """Build a collision-safe filename that preserves the original extension.

    Using a UUID prefix (rather than trusting user-supplied names) avoids
    both filename collisions between concurrent uploads and any residual
    path-traversal risk, on top of secure_filename()'s own sanitization.
    """
    safe_name = secure_filename(original_filename)
    extension = safe_name.rsplit(".", 1)[1].lower() if "." in safe_name else "jpg"
    return f"{uuid.uuid4().hex}.{extension}"


def save_uploaded_image(file: FileStorage, upload_folder: str) -> str:
    """Save an uploaded file to disk under a unique name.

    Args:
        file: The Werkzeug FileStorage object from `request.files`.
            Assumed to have already passed validation (see validators.py).
        upload_folder: Directory to save into (created if missing).

    Returns:
        The filename (not full path) the image was saved as — callers
        combine this with the upload folder or a static URL as needed.
    """
    Path(upload_folder).mkdir(parents=True, exist_ok=True)

    filename = generate_unique_filename(file.filename)
    destination = Path(upload_folder) / filename

    file.stream.seek(0)
    file.save(destination)

    return filename


def load_and_preprocess_image(
    image_source: str | Path | BinaryIO, image_size: int = 224
) -> np.ndarray:
    """Load an image and preprocess it into a model-ready batch tensor.

    Steps (must match training exactly):
        1. Load and force RGB (drops alpha channel / handles grayscale
           fundus scans consistently).
        2. Resize to (image_size, image_size).
        3. Apply EfficientNet's preprocess_input (same normalization used
           in training/data_generator.py).
        4. Add a batch dimension, since Keras models expect
           (batch, height, width, channels).

    Args:
        image_source: A file path (str/Path) or an open binary stream.
        image_size: Target square size matching the trained model's input.

    Returns:
        A float32 numpy array of shape (1, image_size, image_size, 3),
        ready to pass directly to model.predict().
    """
    # Imported lazily so modules that only need save_uploaded_image() /
    # generate_unique_filename() (e.g. route handlers, tests) don't pay
    # TensorFlow's import cost just for importing this file.
    from tensorflow.keras.applications.efficientnet import preprocess_input

    with Image.open(image_source) as img:
        img = img.convert("RGB")
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(img, dtype=np.float32)

    array = preprocess_input(array)
    return np.expand_dims(array, axis=0)
