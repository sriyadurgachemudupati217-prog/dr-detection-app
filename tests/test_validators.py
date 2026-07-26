"""Unit tests for app.utils.validators."""

import io

import pytest
from werkzeug.datastructures import FileStorage

from app.utils.validators import (
    has_allowed_extension,
    is_valid_image,
    is_within_size_limit,
    validate_upload,
)

ALLOWED = {"png", "jpg", "jpeg"}
MAX_BYTES = 10 * 1024 * 1024


class TestHasAllowedExtension:
    def test_accepts_allowed_extension(self):
        assert has_allowed_extension("scan.jpg", ALLOWED) is True

    def test_is_case_insensitive(self):
        assert has_allowed_extension("scan.JPG", ALLOWED) is True

    def test_rejects_disallowed_extension(self):
        assert has_allowed_extension("scan.exe", ALLOWED) is False

    def test_rejects_no_extension(self):
        assert has_allowed_extension("scan", ALLOWED) is False


class TestIsWithinSizeLimit:
    def test_accepts_small_file(self):
        stream = io.BytesIO(b"x" * 100)
        assert is_within_size_limit(stream, MAX_BYTES) is True

    def test_rejects_oversized_file(self):
        stream = io.BytesIO(b"x" * (MAX_BYTES + 1))
        assert is_within_size_limit(stream, MAX_BYTES) is False

    def test_rewinds_stream_after_check(self):
        stream = io.BytesIO(b"hello world")
        is_within_size_limit(stream, MAX_BYTES)
        assert stream.tell() == 0


class TestIsValidImage:
    def test_accepts_real_image(self, valid_image_bytes):
        assert is_valid_image(valid_image_bytes) is True

    def test_rejects_garbage_bytes_with_image_extension(self):
        stream = io.BytesIO(b"this is not an image, just plain text pretending to be one")
        assert is_valid_image(stream) is False

    def test_rewinds_stream_after_check(self, valid_image_bytes):
        is_valid_image(valid_image_bytes)
        assert valid_image_bytes.tell() == 0


class TestValidateUpload:
    def test_valid_image_passes(self, valid_image_bytes):
        file = FileStorage(stream=valid_image_bytes, filename="fundus.jpg")
        result = validate_upload(file, ALLOWED, MAX_BYTES)
        assert result.is_valid is True
        assert result.error_message is None

    def test_no_file_selected(self):
        result = validate_upload(None, ALLOWED, MAX_BYTES)
        assert result.is_valid is False
        assert "no file" in result.error_message.lower()

    def test_empty_filename(self):
        file = FileStorage(stream=io.BytesIO(b""), filename="")
        result = validate_upload(file, ALLOWED, MAX_BYTES)
        assert result.is_valid is False

    def test_disallowed_extension(self):
        file = FileStorage(stream=io.BytesIO(b"data"), filename="malware.exe")
        result = validate_upload(file, ALLOWED, MAX_BYTES)
        assert result.is_valid is False
        assert "unsupported file type" in result.error_message.lower()

    def test_oversized_file(self):
        stream = io.BytesIO(b"x" * (MAX_BYTES + 1))
        file = FileStorage(stream=stream, filename="huge.jpg")
        result = validate_upload(file, ALLOWED, MAX_BYTES)
        assert result.is_valid is False
        assert "too large" in result.error_message.lower()

    def test_spoofed_extension_with_invalid_image_data(self):
        stream = io.BytesIO(b"not actually a jpeg despite the name")
        file = FileStorage(stream=stream, filename="fake.jpg")
        result = validate_upload(file, ALLOWED, MAX_BYTES)
        assert result.is_valid is False
        assert "not a valid" in result.error_message.lower()
