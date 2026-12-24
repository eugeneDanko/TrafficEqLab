"""Portable references to checked project publications."""

from .references import (
    PublicationRef, PublicationReferenceError, capture_reference, verify_reference,
)

__all__ = ["PublicationRef", "PublicationReferenceError", "capture_reference", "verify_reference"]
