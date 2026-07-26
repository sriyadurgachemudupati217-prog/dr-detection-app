"""Unit tests for app.model.predictor."""

import numpy as np
import pytest

from app.model.labels import CLASS_NAMES
from app.model.predictor import (
    ModelNotLoadedError,
    _build_result,
    is_model_loaded,
    load_prediction_model,
    predict,
)


class TestLoadPredictionModel:
    def test_raises_when_model_file_missing(self, tmp_path):
        missing_path = str(tmp_path / "does_not_exist.h5")
        with pytest.raises(ModelNotLoadedError, match="No trained model found"):
            load_prediction_model(missing_path)

    def test_loads_and_caches_model(self, fake_trained_model, app):
        model = load_prediction_model(app.config["MODEL_PATH"])
        assert model is fake_trained_model
        assert is_model_loaded() is True

    def test_returns_cached_model_on_second_call(self, fake_trained_model, app, mock_keras_model):
        load_prediction_model(app.config["MODEL_PATH"])
        load_prediction_model(app.config["MODEL_PATH"])
        # load_model() should only be called once — the second call hits the cache.
        assert mock_keras_model.load_model.call_count == 1


class TestBuildResult:
    def test_selects_highest_probability_class(self):
        # Order matches CLASS_NAMES: Mild, Moderate, No_DR, Proliferative_DR, Severe
        raw_probs = np.array([0.05, 0.70, 0.10, 0.05, 0.10])
        result = _build_result(raw_probs)

        assert result.predicted_class == "Moderate"
        assert result.confidence == pytest.approx(0.70)

    def test_probabilities_sum_to_one(self):
        raw_probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        result = _build_result(raw_probs)

        total = sum(p.probability for p in result.all_probabilities)
        assert total == pytest.approx(1.0)

    def test_all_probabilities_sorted_descending(self):
        raw_probs = np.array([0.1, 0.4, 0.05, 0.05, 0.4])
        result = _build_result(raw_probs)

        probs = [p.probability for p in result.all_probabilities]
        assert probs == sorted(probs, reverse=True)

    def test_severity_matches_predicted_class(self):
        # Severe is index 4 (severity=3 per CLASS_INFO)
        raw_probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        result = _build_result(raw_probs)

        assert result.predicted_class == "Severe"
        assert result.severity == 3

    def test_raises_on_class_count_mismatch(self):
        with pytest.raises(ValueError, match="must match"):
            _build_result(np.array([0.5, 0.5]))

    def test_all_class_names_present_in_output(self):
        raw_probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        result = _build_result(raw_probs)

        result_class_names = {p.class_name for p in result.all_probabilities}
        assert result_class_names == set(CLASS_NAMES)


class TestPredict:
    def test_end_to_end_predict_returns_expected_result(
        self, fake_trained_model, app, tmp_path, valid_image_bytes
    ):
        # No_DR is index 2 in CLASS_NAMES
        fake_trained_model.predict.return_value = np.array(
            [[0.02, 0.03, 0.85, 0.05, 0.05]]
        )

        image_path = tmp_path / "fundus.jpg"
        image_path.write_bytes(valid_image_bytes.read())

        result = predict(
            image_source=str(image_path),
            model_path=app.config["MODEL_PATH"],
            image_size=app.config["IMAGE_SIZE"],
        )

        assert result.predicted_class == "No_DR"
        assert result.confidence == pytest.approx(0.85)

    def test_raises_model_not_loaded_when_no_model_file(self, app, tmp_path, valid_image_bytes):
        image_path = tmp_path / "fundus.jpg"
        image_path.write_bytes(valid_image_bytes.read())

        with pytest.raises(ModelNotLoadedError):
            predict(
                image_source=str(image_path),
                model_path=str(tmp_path / "nonexistent.h5"),
                image_size=224,
            )
