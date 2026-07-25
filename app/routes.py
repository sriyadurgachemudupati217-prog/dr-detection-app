"""
Route definitions for the DR Detection app.

NOTE: This is a placeholder blueprint for Phase 1 (scaffolding) so the
application is runnable end-to-end. Upload handling, prediction, and
error-handling routes are added in Phase 4.
"""

from flask import Blueprint, jsonify

main_bp = Blueprint("main", __name__)


@main_bp.route("/health", methods=["GET"])
def health_check():
    """Basic liveness check — useful for deployment platforms and CI."""
    return jsonify(status="ok"), 200
