"""
Shared pytest fixtures for the test suite.

IMPORTANT: TensorFlow is mocked out via sys.modules *before* anything in
`app.*` is imported, at module import time (not inside a fixture). This
lets the full test suite run in environments without TensorFlow installed
(e.g. lightweight CI runners) or without a real trained model file, while
still exercising all the real Flask/Jinja/validation logic around it.

If you want to run these tests against the real TensorFlow/Keras stack
instead (e.g. to catch a genuine model-loading regression), delete this
mocking block and install tensorflow — everything else in the suite is
written against the same public interfaces either way.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

if "tensorflow" not in sys.modules:
    tf_mock = MagicMock()
    keras_models_mock = MagicMock()
    efficientnet_mock = MagicMock()

    # A harmless default: pass array data through unchanged so tests that
    # don't care about exact preprocessing values still get a real ndarray
    # shape back rather than a MagicMock.
    efficientnet_mock.preprocess_input = lambda x: x

    sys.modules["tensorflow"] = tf_mock
    sys.modules["tensorflow.keras"] = MagicMock()
    sys.modules["tensorflow.keras.models"] = keras_models_mock
    sys.modules["tensorflow.keras.applications"] = MagicMock()
    sys.modules["tensorflow.keras.applications.efficientnet"] = efficientnet_mock

import io

import numpy as np
import pytest
from PIL import Image

from app import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app(tmp_path):
    """Build a Flask app configured for testing, with isolated temp dirs."""
    flask_app = create_app("testing")
    flask_app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    flask_app.config["MODEL_PATH"] = str(tmp_path / "model" / "dr_effnet_model.h5")
    yield flask_app


@pytest.fixture
def client(app):
    """A Flask test client bound to the `app` fixture."""
    return app.test_client()


@pytest.fixture
def mock_keras_model():
    """Access the mocked tensorflow.keras.models module to configure load_model()."""
    return sys.modules["tensorflow.keras.models"]


@pytest.fixture
def fake_trained_model(app, mock_keras_model):
    """Create a placeholder model file on disk and stub load_model() to return
    a fake Keras model whose .predict() can be configured per-test.

    Returns the fake model object so tests can set `.predict.return_value`.
    """
    model_path = Path(app.config["MODEL_PATH"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.touch()

    fake_model = MagicMock()
    mock_keras_model.load_model.reset_mock()
    mock_keras_model.load_model.return_value = fake_model

    # Reset the predictor module's cached singleton between tests so each
    # test's fake_model is actually the one used, not a previous test's.
    import app.model.predictor as predictor_module
    predictor_module._model = None
    predictor_module._model_path = None

    return fake_model


def make_test_image_bytes(size=(100, 100), color=(200, 50, 50), fmt="JPEG"):
    """Build an in-memory valid image file, for use as an upload payload."""
    img = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    buffer.seek(0)
    return buffer


@pytest.fixture
def valid_image_bytes():
    """A ready-to-use small valid JPEG image as a BytesIO stream."""
    return make_test_image_bytes()
