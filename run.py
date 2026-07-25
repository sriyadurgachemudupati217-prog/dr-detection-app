"""
Entry point for running the Flask development server.

Usage:
    python run.py

For production, use a WSGI server instead, e.g.:
    gunicorn "run:app" --bind 0.0.0.0:5000 --workers 2 --timeout 120
"""

import os

from app import create_app

app = create_app(os.environ.get("FLASK_ENV", "development"))

if __name__ == "__main__":
    app.run(
        host=app.config["HOST"],
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )
