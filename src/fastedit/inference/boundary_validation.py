from __future__ import annotations


class BoundaryValidationError(ValueError):
    """Raised when a candidate changes bytes outside its approved insertion."""
