from __future__ import annotations

from functools import lru_cache
import hashlib
import hmac
import json
import secrets
from typing import Any

from app.config import get_settings


def canonical_json_str(payload: Any) -> str:
    """Serialize any JSON-like value canonically for deterministic HMAC/SHA digests."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256_hex(payload: Any) -> str:
    text = payload if isinstance(payload, str) else canonical_json_str(payload)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditHmacHasher:
    """Per-instance keyed HMAC-SHA256 fingerprint helper for privacy-safe audit correlation."""

    def __init__(self, key_bytes: bytes | None = None) -> None:
        self._key = key_bytes if key_bytes else secrets.token_bytes(32)

    def fingerprint(self, value: Any, *, length: int = 16) -> str:
        text = value if isinstance(value, str) else canonical_json_str(value)
        digest = hmac.new(self._key, text.encode("utf-8"), hashlib.sha256).hexdigest()
        return digest[: max(8, min(64, length))]

    def verify(self, value: Any, expected_fingerprint: str) -> bool:
        actual = self.fingerprint(value, length=len(expected_fingerprint))
        return hmac.compare_digest(actual.encode("utf-8"), expected_fingerprint.encode("utf-8"))


@lru_cache(maxsize=1)
def get_audit_hasher() -> AuditHmacHasher:
    settings = get_settings()
    secret = (settings.audit_hmac_secret or "").strip()
    key_bytes = secret.encode("utf-8") if secret else secrets.token_bytes(32)
    return AuditHmacHasher(key_bytes=key_bytes)
