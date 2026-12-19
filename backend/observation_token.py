"""Short-lived signed observation tokens for the Why APIs.

The browser receives an ``observation_token`` from ``/api/aqi`` and echoes it
back to ``/api/why`` or ``/api/why/stream``. This stops clients from fabricating
AQI observations (and therefore LLM narratives/cost) while keeping the flow
fast: no second server-side observation fetch is needed.

The token is only secure when ``OBSERVATION_TOKEN_SECRET`` is set in
production. ``ENFORCE_OBSERVATION_TOKENS=1`` makes missing/invalid tokens a
400 instead of a soft skip.
"""

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional


def sign_observation(
    location: Dict[str, Any],
    observation: Dict[str, Any],
    secret: str,
    max_age_seconds: int = 600,
) -> Optional[str]:
    """Return a signed token, or None when no secret is configured."""
    if not secret:
        return None
    body = {
        "v": 2,
        "location": location,
        "observation": observation,
        "exp": int(time.time()) + max_age_seconds,
    }
    message = json.dumps(body, sort_keys=True, separators=(",", ":"))
    signature = hmac.new(
        secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    raw = f"{message}.{signature}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def read_observation_token(token: Optional[str], secret: str) -> Optional[dict]:
    """Accept only signed full envelopes. A v1 token never authenticated the provider."""
    if not secret or not isinstance(token, str) or not token:
        return None
    try:
        raw = base64.urlsafe_b64decode(token).decode("utf-8")
        message, signature = raw.rsplit(".", 1)
        expected = hmac.new(
            secret.encode(), message.encode(), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        body = json.loads(message)
        if body["v"] != 2 or body["exp"] <= time.time():
            return None
        return body
    except (ValueError, TypeError, KeyError):
        return None


def verify_observation_token(token, location, observation, secret) -> bool:
    body = read_observation_token(token, secret)
    return bool(
        body and body["location"] == location and body["observation"] == observation
    )
