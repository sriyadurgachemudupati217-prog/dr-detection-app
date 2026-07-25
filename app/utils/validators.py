"""
Upload validation utilities.

Validation happens in layers, cheapest checks first, so a malformed or
malicious upload is rejected before it ever reaches PIL or TensorFlow:
    1. Filename presence
    2. Extension whitelist
    3. File size limit
    4. Actual image integrity (via PIL) — catches files with a spoofed
       extension (e.g. a renamed .exe) that a naive extension check would miss
"""

from dataclasses import dataclass
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage


@dataclass
class ValidationResult:
    """Outcome of validating an uploaded file."""

    is_valid: bool
    error_message: str | None = None


def has_allowed_extension(filename: str, allowed_extensions: set[str]) -> bool:
    """Check the filename's extension against a case-insensitive whitelist."""
    if "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in allowed_extensions


def is_within_size_limit(file_stream: BinaryIO, max_bytes: int) -> bool:
    """Check a file stream's size without fully loading it into memory.

    Seeks to the end to measure size, then rewinds — the caller (or a
    subsequent read) gets an untouched stream regardless of the outcome.
    """
    file_stream.seek(0, 2)  # seek to end
    size = file_stream.tell()
    file_stream.seek(0)  # rewind for downstream use
    return size <= max_bytes


def is_valid_image(file_stream: BinaryIO) -> bool:
    """Verify the stream is actually a decodable image, not just named like one.

    Uses PIL's verify(), which checks file integrity without decoding full
    pixel data. The stream is rewound afterward so it remains usable for
    the real image load that follows in the preprocessing step.
    """
    try:
        with Image.open(file_stream) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    finally:
        file_stream.seek(0)


def validate_upload(
    file: FileStorage,
    allowed_extensions: set[str],
    max_bytes: int,
) -> ValidationResult:
    """Run the full validation chain against an uploaded file.

    Args:
        file: The Werkzeug FileStorage object from `request.files`.
        allowed_extensions: e.g. {"png", "jpg", "jpeg"}.
        max_bytes: Maximum allowed file size in bytes.

    Returns:
        A ValidationResult indicating success, or failure with a
        user-facing error message.
    """
    if file is None or file.filename == "":
        return ValidationResult(is_valid=False, error_message="No file was selected.")

    if not has_allowed_extension(file.filename, allowed_extensions):
        allowed = ", ".join(sorted(allowed_extensions))
        return ValidationResult(
            is_valid=False,
            error_message=f"Unsupported file type. Allowed types: {allowed}.",
        )

    if not is_within_size_limit(file.stream, max_bytes):
        max_mb = max_bytes / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            error_message=f"File is too large. Maximum size is {max_mb:.0f} MB.",
        )

    if not is_valid_image(file.stream):
        return ValidationResult(
            is_valid=False,
            error_message="The uploaded file is not a valid or readable image.",
        )

    return ValidationResult(is_valid=True)
