# utils.py
# Shared helpers. Document loading and .env loading live here
# so main.py stays orchestration-only.

import os
from pathlib import Path  # Path is a safer, object-style way to work with file paths


def load_env(file_path: str = ".env") -> None:
    # Read KEY=value lines into os.environ. Does not overwrite a value
    # that is already set in the real environment.
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f".env not found: {file_path}")

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())

# Default document used by this project.
POLICY_PATH = "data/documents/security_policy.txt"


def load_document(file_path: str) -> str:
    """Read any text file from disk and return its full contents."""
    path = Path(file_path)

    # Fail early if the path is wrong. An empty string would hide the bug.
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    # encoding="utf-8" so special characters do not break the read.
    return path.read_text(encoding="utf-8")


def load_security_policy() -> str:
    """Load the project security policy using the default path above."""
    return load_document(POLICY_PATH)
