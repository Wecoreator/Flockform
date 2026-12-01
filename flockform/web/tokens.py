"""Short-lived signed tokens that bind an uploaded result to a recipe this server issued."""
import base64
import hashlib
import hmac
import json
import time


def _signature(secret: str, body: str) -> str:
    key = hashlib.sha256(("result-token|" + secret).encode()).digest()
    return hmac.new(key, body.encode(), "sha256").hexdigest()


def issue(secret: str, cache_key: str, summary: dict, ttl_seconds: int, now: float | None = None,
          extra: dict | None = None) -> str:
    """`extra` rides along signed (e.g. what a genuine result looks like, where the pin was)."""
    claims = {"k": cache_key, "s": summary, "e": int((now if now is not None else time.time()) + ttl_seconds),
              "x": extra or {}}
    body = base64.urlsafe_b64encode(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode()).decode()
    return f"{body}.{_signature(secret, body)}"


def verify(secret: str, token: str, cache_key: str, now: float | None = None) -> dict | None:
    """Return the trusted summary when the token is genuine, unexpired and for `cache_key`."""
    claims = verify_claims(secret, token, cache_key, now)
    return claims["s"] if claims else None


def verify_claims(secret: str, token: str, cache_key: str, now: float | None = None) -> dict | None:
    """Like `verify` but returns every signed claim: {"s": summary, "x": extra}."""
    try:
        body, signature = token.split(".", 1)
        if not hmac.compare_digest(signature, _signature(secret, body)):
            return None
        claims = json.loads(base64.urlsafe_b64decode(body.encode()))
        if claims["k"] != cache_key or claims["e"] < (now if now is not None else time.time()):
            return None
        return claims
    except (ValueError, KeyError, TypeError):
        return None
