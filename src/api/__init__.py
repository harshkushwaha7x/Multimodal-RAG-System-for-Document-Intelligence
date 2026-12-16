"""API package.

The application is loaded lazily so importing cache/auth modules cannot create
a server-to-retrieval circular import during test collection.
"""

__all__ = ["app"]


def __getattr__(name):
    if name == "app":
        from .server import app

        return app
    raise AttributeError(name)
