"""Plain metadata and numeric arrays for portable, pickle-free artifacts."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def plain_metadata(value: Any) -> Any:
    """Copy JSON-shaped metadata, converting NumPy scalars at the boundary.

    Array/tensor payloads belong in the array entries, not opaque metadata.
    Dataset adapters must convert their framework-specific scalar values.
    """
    if isinstance(value, np.generic):
        return plain_metadata(value.item())
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Metadata keys must be strings")
        return {key: plain_metadata(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain_metadata(item) for item in value]
    raise TypeError(f"Expected plain metadata, got {type(value).__name__}: {value!r}")


def metadata_digest(value: Any) -> str:
    encoded = json.dumps(plain_metadata(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def numeric_array(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "buifc":
        raise TypeError(f"{name} must be a numeric array, got {array.dtype}")
    return array
