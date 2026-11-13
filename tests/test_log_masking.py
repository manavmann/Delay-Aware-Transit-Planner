"""Tests for the secret-masking log filter in the logger. No network."""

import io
import logging

import pytest

from transit.logger import poll

TRANSLINK = "tl-key-0123456789"
TRANSITLAND = "land-key-abcdef"
WEBHOOK = "https://hooks.example.org/private/987/webhook-token"  # not a discord.com URL


@pytest.fixture
def secrets_env(monkeypatch):
    """Set all three secret variables."""
    monkeypatch.setenv("TRANSLINK_API_KEY", TRANSLINK)
    monkeypatch.setenv("TRANSITLAND_API_KEY", TRANSITLAND)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)


@pytest.fixture
def logged(tmp_path):
    """Set up the logger's real handlers on a temp file; yield a function returning its text."""
    before = list(poll.log.handlers)
    level = poll.log.level
    root = logging.getLogger()
    root_filters, factory = list(root.filters), logging.getLogRecordFactory()
    log_file = tmp_path / "logs" / "logger.log"
    poll.setup_logging(log_file)
    added = [h for h in poll.log.handlers if h not in before]

    def text() -> str:
        for handler in added:
            handler.flush()
        return log_file.read_text(encoding="utf-8")

    yield text
    for handler in added:
        poll.log.removeHandler(handler)
        handler.close()
    poll.log.setLevel(level)
    root.filters[:] = root_filters
    logging.setLogRecordFactory(factory)


@pytest.fixture
def root_debug():
    """Send root-logger DEBUG output (with no filter of its own) to a StringIO; yield it."""
    root = logging.getLogger()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield stream
    root.removeHandler(handler)
    root.setLevel(level)


def test_every_handler_has_the_filter(logged):
    """Both the file and the stdout handler mask secrets."""
    added = [h for h in poll.log.handlers if isinstance(h, logging.Handler)]
    assert added and all(
        any(isinstance(f, poll.SecretFilter) for f in h.filters) for h in added[-2:]
    )


def test_apikey_query_value_is_masked(logged):
    """Any apikey=... query value is masked, even one that is not a known key."""
    poll.log.info("GET https://gtfsapi.translink.ca/v3/gtfsrealtime?apikey=other-value&x=1")
    text = logged()
    assert "other-value" not in text
    assert "?apikey=***&x=1" in text


@pytest.mark.parametrize(
    "name, value",
    [
        ("TRANSLINK_API_KEY", TRANSLINK),
        ("TRANSITLAND_API_KEY", TRANSITLAND),
        ("DISCORD_WEBHOOK_URL", WEBHOOK),
    ],
)
def test_env_secret_values_are_masked(logged, secrets_env, name, value):
    """The actual value of each secret variable is masked wherever it appears."""
    poll.log.info("headers %s and value %s", {"apikey": value}, value)
    text = logged()
    assert value not in text and text.count("***") == 2


def test_discord_webhook_url_is_masked_without_env(logged, monkeypatch):
    """A discord.com webhook URL is masked even when DISCORD_WEBHOOK_URL is not set."""
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    poll.log.warning("post to https://discord.com/api/webhooks/123/abc-TOKEN failed")
    text = logged()
    assert "abc-TOKEN" not in text and "post to *** failed" in text


def test_debug_messages_are_masked(logged, secrets_env):
    """With the level lowered to DEBUG, debug records are masked too."""
    poll.log.setLevel(logging.DEBUG)
    poll.log.debug("debug key=%s url=%s?apikey=%s", TRANSITLAND, "https://x.test/f", TRANSLINK)
    text = logged()
    assert "DEBUG" in text
    assert TRANSITLAND not in text and TRANSLINK not in text


def test_traceback_text_is_masked(logged, secrets_env):
    """A logged exception's traceback is masked as well as the message."""
    try:
        raise RuntimeError(f"failed for {WEBHOOK}")
    except RuntimeError:
        poll.log.exception("request failed")
    text = logged()
    assert "RuntimeError: failed for ***" in text and WEBHOOK not in text


def test_stdout_is_masked(logged, secrets_env):
    """The stdout handler (journalctl on the server) gets the masked text."""
    (stdout_handler,) = [
        h for h in poll.log.handlers[-2:] if not isinstance(h, logging.FileHandler)
    ]
    stream = io.StringIO()
    stdout_handler.setStream(stream)
    poll.log.info("key %s", TRANSLINK)
    out = stream.getvalue()
    assert TRANSLINK not in out and "key ***" in out


def test_mask_secrets_ignores_unset_and_empty_values():
    """None and "" are not treated as secrets (an empty one would mask every gap)."""
    assert poll.mask_secrets("plain text", [None, ""]) == "plain text"


def test_mask_secrets_longest_value_first():
    """When one secret contains another, the whole longer value is masked."""
    assert poll.mask_secrets("a abc", ["ab", "abc"]) == "a ***"


def test_root_logger_debug_apikey_is_masked(logged, root_debug):
    """A DEBUG message logged on the root logger has its apikey=... value masked."""
    logging.getLogger().debug('"GET /v3/gtfsrealtime?apikey=root-secret HTTP/1.1" 200')
    out = root_debug.getvalue()
    assert "root-secret" not in out and "apikey=***" in out
    assert any(isinstance(f, poll.SecretFilter) for f in logging.getLogger().filters)


def test_http_library_request_line_is_masked(logged, root_debug, secrets_env):
    """A child logger's record (urllib3's request line) is masked before any handler sees it."""
    logging.getLogger("urllib3.connectionpool").debug(
        '%s://%s:%s "%s %s %s" %s',
        "https",
        "gtfsapi.translink.ca",
        443,
        "GET",
        f"/v3/gtfsrealtime?apikey={TRANSLINK}",
        "HTTP/1.1",
        200,
    )
    out = root_debug.getvalue()
    assert TRANSLINK not in out and "apikey=***" in out


def test_bad_format_is_masked_not_raised(logged, root_debug, secrets_env):
    """A log call whose arguments do not fit its format still logs, masked, without raising."""
    logging.getLogger("other").warning("only one %s", TRANSITLAND, "extra")
    out = root_debug.getvalue()
    assert TRANSITLAND not in out and "***" in out


def test_install_secret_masking_is_idempotent(logged):
    """Calling it again adds no second root filter and does not re-wrap the factory."""
    factory = logging.getLogRecordFactory()
    poll.install_secret_masking()
    root_filters = [f for f in logging.getLogger().filters if isinstance(f, poll.SecretFilter)]
    assert len(root_filters) == 1 and logging.getLogRecordFactory() is factory


def test_notify_masks_secrets_before_posting(monkeypatch, secrets_env):
    """Discord messages are masked too: key values, apikey= values and webhook URLs."""
    sent = []

    class Ok:
        def raise_for_status(self):
            """Accept the post."""

    monkeypatch.setattr(poll.requests, "post", lambda url, **kw: sent.append(kw["json"]) or Ok())
    poll.notify(f"AUTH_FAIL {TRANSITLAND} url?apikey=zzz {WEBHOOK}", WEBHOOK)
    assert sent == [{"content": "AUTH_FAIL *** url?apikey=*** ***"}]
