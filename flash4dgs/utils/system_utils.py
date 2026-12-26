"""Filesystem helpers."""

import os


def mkdir_p(folder_path):
    """Create folder_path and missing parents; succeed if it already exists as a directory."""
    os.makedirs(folder_path, exist_ok=True)
