"""Integration tests for app.routes — exercises the real Flask request/response cycle."""

import io

import numpy as np


class TestHealthCheck:
    def test_returns_200_and_ok_status(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.get_json() == {"status": "ok"}


class TestIndexPage:
    def test_renders_with_empty_result_state(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert b"Upload a fundus photo to see the predicted" in response.data

    def test_renders_page_title(self, client):
        response = client.get("/")
        assert b"RetinaScope" in response.data


class TestPredictRoute_ValidationFailures:
    def test_no_file_redirects_with_flash(self, client):
        response = client.post("/predict", data={}, content_type="multipart/form-data")
        assert response.status_code == 302

        follow = client.get(response.location)
        assert b"no file" in follow.data.lower() or b"select" in follow.data.lower()

    def test_disallowed_extension_redirects_with_flash(self, client):
        response = client.post(
            "/predict",
            data={"image": (io.BytesIO(b"data"), "malware.exe")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 302

        follow = client.get(response.location)
        assert b"unsupported file type" in follow.data.lower()

    def test_spoofed_extension_redirects_with_flash(self, client):
        response = client.post(
            "/predict",
            data={"image": (io.BytesIO(b"not a real image"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 302

        follow = client.get(response.location)
        assert b"valid" in follow.data.lower()


class TestPredictRoute_ModelUnavailable:
    def test_valid_image_but_no_model_shows_warning(self, client, valid_image_bytes):
        response = client.post(
            "/predict",
            data={"image": (valid_image_bytes, "fundus.jpg")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 302

        follow = client.get(response.location)
        assert b"model" in follow.data.lower()


class TestPredictRoute_HappyPath:
    def test_valid_prediction_renders_result(
        self, client, fake_trained_model, valid_image_bytes
    ):
        # Proliferative_DR is index 3 in CLASS_NAMES (Mild, Moderate, No_DR, Proliferative_DR, Severe)
        fake_trained_model.predict.return_value = np.array(
            [[0.02, 0.03, 0.05, 0.85, 0.05]]
        )

        response = client.post(
            "/predict",
            data={"image": (valid_image_bytes, "fundus.jpg")},
            content_type="multipart/form-data",
        )

        assert response.status_code == 200
        body = response.data.decode()
        assert "Proliferative DR" in body
        assert "85.0" in body

    def test_uploaded_image_is_displayed(self, client, fake_trained_model, valid_image_bytes):
        fake_trained_model.predict.return_value = np.array(
            [[0.2, 0.2, 0.2, 0.2, 0.2]]
        )

        response = client.post(
            "/predict",
            data={"image": (valid_image_bytes, "fundus.jpg")},
            content_type="multipart/form-data",
        )

        assert b"/static/uploads/" in response.data

    def test_severity_spectrum_pointer_position_matches_prediction(
        self, client, fake_trained_model, valid_image_bytes
    ):
        # Severe is index 4, severity level 3 -> pointer should sit at 3/4 = 75%
        fake_trained_model.predict.return_value = np.array(
            [[0.0, 0.0, 0.0, 0.0, 1.0]]
        )

        response = client.post(
            "/predict",
            data={"image": (valid_image_bytes, "fundus.jpg")},
            content_type="multipart/form-data",
        )

        assert b"left: 75.0%" in response.data


class TestErrorHandlers:
    def test_404_page_renders(self, client):
        response = client.get("/this-route-does-not-exist")
        assert response.status_code == 404
        assert b"This page isn" in response.data
