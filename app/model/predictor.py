"""
Inference layer: loads the trained model once and exposes a simple
predict() function for the Flask routes to call.

The model is loaded lazily as a module-level singleton (on first use, not
at import time) so importing this module never fails just because the
model file isn't present yet — useful for tests and for running the app
before training has produced a model. The actual prediction call fails
loudly and specifically if the model truly isn't available.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from tensorflow.keras.models import Model, load_model

from app.model.labels import CLASS_NAMES, get_class_info
from app.utils.image_utils import load_and_preprocess_image

logger = logging.getLogger(__name__)

_model: Model | None = None
_model_path: str | None = None


@dataclass
class ClassProbability:
    """A single class's predicted probability, with display metadata."""

    class_name: str
    label: str
    probability: float
    color: str


@dataclass
class PredictionResult:
    """The full result of running inference on one image."""

    predicted_class: str          # Raw class name, e.g. "Moderate"
    predicted_label: str          # Display label, e.g. "Moderate"
    confidence: float             # Probability of the predicted class, 0-1
    description: str              # Clinical description for the UI
    severity: int                 # 0-4, for severity-based styling
    color: str                    # Hex color for the predicted class
    all_probabilities: list[ClassProbability]  # Full distribution, sorted desc


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested but no trained model is available."""


def load_prediction_model(model_path: str, force_reload: bool = False) -> Model:
    """Load (or return the cached) trained Keras model.

    Args:
        model_path: Path to the saved .h5 model file.
        force_reload: If True, reload from disk even if a model is already
            cached (useful in tests, or after replacing the model file).

    Returns:
        The loaded Keras Model instance.

    Raises:
        ModelNotLoadedError: If the model file does not exist at model_path.
    """
    global _model, _model_path

    if _model is not None and not force_reload and _model_path == model_path:
        return _model

    if not Path(model_path).exists():
        raise ModelNotLoadedError(
            f"No trained model found at '{model_path}'. Train a model first "
            f"with training/train.py, or set MODEL_PATH to point at an "
            f"existing .h5 file."
        )

    logger.info("Loading model from %s ...", model_path)
    _model = load_model(model_path)
    _model_path = model_path
    logger.info("Model loaded successfully.")
    return _model


def is_model_loaded() -> bool:
    """Check whether a model is currently cached in memory."""
    return _model is not None


def predict(
    image_source: str | Path | BinaryIO,
    model_path: str,
    image_size: int = 224,
) -> PredictionResult:
    """Run DR stage prediction on a single image.

    Args:
        image_source: A file path or open binary stream of the image
            (already validated by app.utils.validators).
        model_path: Path to the trained .h5 model (passed through to
            load_prediction_model, which caches after the first call).
        image_size: Must match the size the model was trained on.

    Returns:
        A PredictionResult with the predicted class, confidence, and the
        full probability distribution across all classes.

    Raises:
        ModelNotLoadedError: If no trained model is available.
    """
    model = load_prediction_model(model_path)

    input_tensor = load_and_preprocess_image(image_source, image_size=image_size)
    raw_probabilities = model.predict(input_tensor, verbose=0)[0]

    return _build_result(raw_probabilities)


def _build_result(raw_probabilities: np.ndarray) -> PredictionResult:
    """Translate a raw softmax output array into a structured PredictionResult.

    CLASS_NAMES order (from app.model.labels) must match the class index
    order the model was trained with — flow_from_directory sorts folder
    names lexicographically, and CLASS_NAMES mirrors that exact order.
    """
    if len(raw_probabilities) != len(CLASS_NAMES):
        raise ValueError(
            f"Model output has {len(raw_probabilities)} classes but "
            f"{len(CLASS_NAMES)} class names are configured in labels.py. "
            f"These must match."
        )

    all_probabilities = []
    for class_name, probability in zip(CLASS_NAMES, raw_probabilities):
        info = get_class_info(class_name)
        all_probabilities.append(
            ClassProbability(
                class_name=class_name,
                label=info["label"],
                probability=float(probability),
                color=info["color"],
            )
        )

    all_probabilities.sort(key=lambda p: p.probability, reverse=True)
    top = all_probabilities[0]
    top_info = get_class_info(top.class_name)

    return PredictionResult(
        predicted_class=top.class_name,
        predicted_label=top.label,
        confidence=top.probability,
        description=top_info["description"],
        severity=top_info["severity"],
        color=top_info["color"],
        all_probabilities=all_probabilities,
    )
