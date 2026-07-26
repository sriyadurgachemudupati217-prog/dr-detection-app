"""Unit tests for app.utils.image_utils."""

import numpy as np
import pytest
from PIL import Image
from werkzeug.datastructures import FileStorage

from app.utils.image_utils import (
    generate_unique_filename,
    load_and_preprocess_image,
    save_uploaded_image,
)


class TestGenerateUniqueFilename:
    def test_preserves_extension_lowercased(self):
        filename = generate_unique_filename("Fundus Scan.JPG")
        assert filename.endswith(".jpg")

    def test_generates_unique_names_for_same_input(self):
        name1 = generate_unique_filename("scan.png")
        name2 = generate_unique_filename("scan.png")
        assert name1 != name2

    def test_defaults_to_jpg_when_no_extension(self):
        filename = generate_unique_filename("noextension")
        assert filename.endswith(".jpg")

    def test_sanitizes_path_traversal_attempt(self):
        filename = generate_unique_filename("../../etc/passwd.png")
        assert "/" not in filename
        assert ".." not in filename
        assert filename.endswith(".png")


class TestSaveUploadedImage:
    def test_saves_file_and_returns_filename(self, tmp_path, valid_image_bytes):
        file = FileStorage(stream=valid_image_bytes, filename="fundus.jpg")
        upload_folder = tmp_path / "uploads"

        saved_filename = save_uploaded_image(file, str(upload_folder))

        saved_path = upload_folder / saved_filename
        assert saved_path.exists()
        # Confirm it's actually a readable image, not just bytes on disk.
        with Image.open(saved_path) as img:
            assert img.size == (100, 100)

    def test_creates_upload_folder_if_missing(self, tmp_path, valid_image_bytes):
        upload_folder = tmp_path / "does" / "not" / "exist" / "yet"
        assert not upload_folder.exists()

        file = FileStorage(stream=valid_image_bytes, filename="fundus.jpg")
        save_uploaded_image(file, str(upload_folder))

        assert upload_folder.exists()

    def test_path_traversal_filename_does_not_escape_upload_folder(
        self, tmp_path, valid_image_bytes
    ):
        upload_folder = tmp_path / "uploads"
        file = FileStorage(stream=valid_image_bytes, filename="../../../etc/passwd.jpg")

        saved_filename = save_uploaded_image(file, str(upload_folder))

        # The saved file must live inside upload_folder, not escape it.
        saved_path = (upload_folder / saved_filename).resolve()
        assert str(saved_path).startswith(str(upload_folder.resolve()))


class TestLoadAndPreprocessImage:
    def test_returns_correctly_shaped_batch_tensor(self, tmp_path, valid_image_bytes):
        image_path = tmp_path / "fundus.jpg"
        image_path.write_bytes(valid_image_bytes.read())

        tensor = load_and_preprocess_image(str(image_path), image_size=224)

        assert tensor.shape == (1, 224, 224, 3)
        assert tensor.dtype == np.float32

    def test_converts_grayscale_to_rgb(self, tmp_path):
        grayscale_path = tmp_path / "gray.jpg"
        Image.new("L", (50, 50), color=128).save(grayscale_path)

        tensor = load_and_preprocess_image(str(grayscale_path), image_size=64)

        # RGB conversion must produce 3 channels even from a grayscale source.
        assert tensor.shape == (1, 64, 64, 3)

    def test_resizes_to_requested_size(self, tmp_path):
        image_path = tmp_path / "big.jpg"
        Image.new("RGB", (500, 500), color=(10, 20, 30)).save(image_path)

        tensor = load_and_preprocess_image(str(image_path), image_size=128)

        assert tensor.shape == (1, 128, 128, 3)
