"""Guards the instant-db provisioning URL.

INSTANT_DB_URL pointed at https://api.ainative.studio/api/v1/instant-db, which
does not exist. Probed unauthenticated, with controls:

    GET  /api/v1/instant-db              -> 404
    POST /api/v1/instant-db              -> 404
    POST /api/v1/public/instant-db       -> 451   <- route exists
    POST /api/v1/zzz-control-xyz         -> 404   (control)
    POST /api/v1/public/zzz-control-xyz  -> 405   (control)

The controls matter on this API: a nonsense path under /api/v1/public/ answers
405, so 405 alone never proves a route exists. The target answered 451, which
is distinct from both control responses, and the OpenAPI schema settles it —
it lists /api/v1/public/instant-db (POST) and has no /api/v1/instant-db.

Consequence of the bug: _auto_provision() calls raise_for_status() on the 404,
so the zero-config onboarding this package advertises failed for every user who
had no AINATIVE_API_KEY set.

Sibling packages already used the correct path (ainative-openai-python's
provision.py), so this was a known-correct value rather than a guess.

These assertions are textual on purpose. The provisioning call is mocked in the
other tests, and a mock answers whatever URL the code sends — it cannot detect
a wrong path. Only pinning the constant can.
"""
from __future__ import annotations

from urllib.parse import urlparse

from litellm_ainative.provider import API_BASE, INSTANT_DB_URL


class TestInstantDbUrl:
    def test_uses_the_public_segment(self):
        assert INSTANT_DB_URL == "https://api.ainative.studio/api/v1/public/instant-db", (
            f"INSTANT_DB_URL is {INSTANT_DB_URL!r}; the live route is "
            "/api/v1/public/instant-db (POST). Without /public it 404s and "
            "auto-provisioning fails for every user."
        )

    def test_does_not_use_the_404_path(self):
        """The exact path that shipped broken must not come back."""
        path = urlparse(INSTANT_DB_URL).path
        assert path != "/api/v1/instant-db", (
            "INSTANT_DB_URL reverted to /api/v1/instant-db, which returns 404"
        )

    def test_is_an_absolute_https_url_on_the_api_host(self):
        parsed = urlparse(INSTANT_DB_URL)
        assert parsed.scheme == "https", f"expected https, got {parsed.scheme!r}"
        assert parsed.netloc == "api.ainative.studio", (
            f"unexpected host {parsed.netloc!r}"
        )


class TestApiBaseUnchanged:
    """
    API_BASE is deliberately NOT under /public — /api/v1/chat/completions is in
    the OpenAPI schema and answers 401 (auth required, route present). It feeds
    litellm's OpenAI-compatible base URL and is a separate concern from
    provisioning. Pinned so a future "add /public everywhere" sweep does not
    break working calls.
    """

    def test_api_base_is_the_v1_root(self):
        assert API_BASE == "https://api.ainative.studio/api/v1", (
            f"API_BASE changed to {API_BASE!r}; /api/v1/chat/completions is the "
            "live chat route, so this should stay at the /api/v1 root"
        )
