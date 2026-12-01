"""Original-file storage boundary; photo identities do not depend on the backend."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

import psycopg


@dataclass(frozen=True)
class AssetReference:
    backend: str
    key: str
    sha256: str
    byte_size: int
    media_type: str


class OriginalStorage(Protocol):
    def put(self, original: bytes, media_type: str) -> AssetReference: ...
    def get(self, reference: AssetReference) -> bytes: ...


def verify_original(original: bytes, reference: AssetReference) -> None:
    if len(original) != reference.byte_size or sha256(original).hexdigest() != reference.sha256:
        raise ValueError("Original asset checksum/size mismatch")


class PostgresOriginalStorage:
    """Lossless, content-addressed originals. Keys also work as future object keys."""

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn

    def put(self, original: bytes, media_type: str) -> AssetReference:
        digest = sha256(original).hexdigest()
        key = f"originals/{digest[:2]}/{digest}"
        existing = self.conn.execute("""
            SELECT backend, storage_key, byte_size, media_type FROM original_assets WHERE content_sha256 = %s
        """, (digest,)).fetchone()
        if existing is not None:
            reference = AssetReference(existing[0], existing[1], digest, existing[2], existing[3])
            verify_original(original, reference)
            return reference
        self.conn.execute("""
            INSERT INTO original_assets (content_sha256, backend, storage_key, byte_size, media_type, original_bytes)
            VALUES (%s, 'postgres', %s, %s, %s, %s)
            ON CONFLICT (content_sha256) DO NOTHING
        """, (digest, key, len(original), media_type, original))
        row = self.conn.execute("""
            SELECT backend, storage_key, byte_size, media_type FROM original_assets WHERE content_sha256 = %s
        """, (digest,)).fetchone()
        reference = AssetReference(row[0], row[1], digest, row[2], row[3])
        verify_original(original, reference)
        return reference

    def get(self, reference: AssetReference) -> bytes:
        if reference.backend != "postgres":
            raise ValueError(f"No original storage adapter installed for {reference.backend!r}")
        row = self.conn.execute("""
            SELECT original_bytes FROM original_assets WHERE content_sha256 = %s AND storage_key = %s
        """, (reference.sha256, reference.key)).fetchone()
        if row is None or row[0] is None:
            raise FileNotFoundError(reference.key)
        original = bytes(row[0])
        verify_original(original, reference)
        return original
