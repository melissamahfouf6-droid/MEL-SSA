"""Utilities for hashed feature transformation of categorical inputs."""

from __future__ import annotations

import hashlib


def airport_to_bucket(airport_code: str, *, num_buckets: int = 100) -> int:
    """Map an IATA airport code to a deterministic hash bucket index.

    Args:
        airport_code: Three-letter IATA code (case-insensitive).
        num_buckets: Number of hash buckets to use for feature representation.

    Returns:
        Deterministic integer index within ``[0, num_buckets)``.
    """

    normalized = airport_code.strip().upper()
    digest = hashlib.md5(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()
    bucket = int(digest, 16) % num_buckets
    return bucket


if __name__ == "__main__":
    sample_codes = ["JFK", "LAX", "SFO", "ORD", "ATL", "CDG", "NRT"]
    buckets = {code: airport_to_bucket(code) for code in sample_codes}
    for code, bucket in buckets.items():
        print(f"{code} -> bucket {bucket}")
