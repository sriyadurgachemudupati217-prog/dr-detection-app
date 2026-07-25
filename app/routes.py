"""
Route definitions for the DR Detection app.

Two user-facing routes:
    GET  /          — renders the upload form
    POST /predict    — validates the upload, saves it, runs inference,
                        and re-renders the page with the result

Plus a JSON /health check and centralized error handlers for oversized
uploads, missing pages, and unexpected server errors.
"""

import logging

from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

from app.model.predictor import ModelNotLoadedError, predict
from app.utils.image_utils import save_uploaded_image
from app.utils.validators import validate_upload

logger = logging.getLogger(__name__)

main_bp = Blueprint("main", __name__)


@main_bp.route("/health", methods=["GET"])
def health_check():
    """Basic liveness check — useful for deployment platforms and CI."""
    return jsonify(status="ok"), 200


@main_bp.route("/", methods=["GET"])
def index():
    """Render the upload form with no result yet."""
    return render_template("index.html", result=None, uploaded_image=None)


@main_bp.route("/predict", methods=["POST"])
def predict_route():
    """Handle an uploaded fundus image: validate, save, predict, render result.

    On any validation failure or prediction error, the user is redirected
    back to the form with a flashed error message rather than shown a raw
    stack trace — this is a clinical-adjacent tool, so failures should be
    clear and non-alarming rather than looking like the app crashed.
    """
    uploaded_file = request.files.get("image")

    validation = validate_upload(
        file=uploaded_file,
        allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
        max_bytes=current_app.config["MAX_CONTENT_LENGTH"],
    )
    if not validation.is_valid:
        flash(validation.error_message, "danger")
        return redirect(url_for("main.index"))

    try:
        saved_filename = save_uploaded_image(
            file=uploaded_file,
            upload_folder=current_app.config["UPLOAD_FOLDER"],
        )
    except OSError:
        logger.exception("Failed to save uploaded file.")
        flash("We couldn't save your image. Please try again.", "danger")
        return redirect(url_for("main.index"))

    saved_path = f"{current_app.config['UPLOAD_FOLDER']}/{saved_filename}"

    try:
        result = predict(
            image_source=saved_path,
            model_path=current_app.config["MODEL_PATH"],
            image_size=current_app.config["IMAGE_SIZE"],
        )
    except ModelNotLoadedError:
        logger.exception("Prediction requested but no trained model is available.")
        flash(
            "The prediction model isn't available yet. Please train a "
            "model first (see training/train.py) and restart the app.",
            "warning",
        )
        return redirect(url_for("main.index"))
    except Exception:
        logger.exception("Unexpected error during prediction.")
        flash(
            "Something went wrong while analyzing your image. Please try again.",
            "danger",
        )
        return redirect(url_for("main.index"))

    uploaded_image_url = url_for("static", filename=f"uploads/{saved_filename}")
    return render_template(
        "index.html", result=result, uploaded_image=uploaded_image_url
    )


def register_error_handlers(app):
    """Attach app-wide error handlers. Called from the app factory."""

    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(413)
    def handle_file_too_large(_error):
        max_mb = app.config["MAX_CONTENT_LENGTH_MB"]
        flash(f"File is too large. Maximum size is {max_mb} MB.", "danger")
        return redirect(url_for("main.index")), 413

    @app.errorhandler(404)
    def handle_not_found(_error):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def handle_server_error(_error):
        logger.exception("Unhandled server error.")
        return render_template("500.html"), 500
