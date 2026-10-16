"""Task builders. Each builder returns a list of clean ``Example`` records."""

from .identifiers import generate_identifiers
from .massive_hi import load_massive_hi

__all__ = ["generate_identifiers", "load_massive_hi"]
