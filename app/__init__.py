"""
Application factory for the Diabetic Retinopathy Detection app.

Using the factory pattern (rather than a module-level `app = Flask(...)`)
keeps the app configurable and testable — tests and different environments
(dev/prod/test) can each build their own isolated app instance.
"""

from flask import Flask

from app.config import get_config


def create_app(config_name: str | None = None) -> Flask:
    """Build and configure a Flask application instance.

    Args:
        config_name: One of "development", "production", "testing", or
            None to fall back to the FLASK_ENV environment variable.

    Returns:
        A fully configured Flask app, ready to run or test.
    """
    app = Flask(__name__)

    config_class = get_config(config_name)
    app.config.from_object(config_class)
    config_class.init_app(app)

    _register_blueprints(app)

    return app


def _register_blueprints(app: Flask) -> None:
    from app.routes import main_bp, register_error_handlers

    app.register_blueprint(main_bp)
    register_error_handlers(app)
