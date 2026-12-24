"""Family 1 — errors a retry can fix.

Transient means the service was momentarily unable, not permanently unwilling. These
must retry — and must stop retrying, because an unbounded retry is an outage
amplifier, not a robustness feature.
"""

import pytest
from botocore.exceptions import ClientError

from agent import call_with_retry, should_retry
from fakes import FlakyModel, client_error

TRANSIENT = [
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
]


@pytest.mark.parametrize("code", TRANSIENT)
def test_transient_codes_are_classified_as_transient(code):
    assert should_retry(client_error(code)) is True


@pytest.mark.parametrize("code", TRANSIENT)
async def test_transient_error_recovers_without_the_caller_noticing(code):
    model = FlakyModel(client_error(code), fail_times=2)

    result = await call_with_retry(model, [])

    assert result.content == "recovered"
    assert model.calls == 3


async def test_connection_reset_is_retried():
    """Not every transient failure arrives as a ClientError; a socket can just drop."""

    model = FlakyModel(ConnectionResetError("connection reset by peer"), fail_times=1)

    result = await call_with_retry(model, [])

    assert result.content == "recovered"
    assert model.calls == 2


async def test_retries_are_bounded():
    """A service that is down stays down. Give up and say so."""

    model = FlakyModel(client_error("ThrottlingException"), fail_times=99)

    with pytest.raises(ClientError):
        await call_with_retry(model, [])

    assert 1 < model.calls <= 4, f"expected a bounded ladder, got {model.calls} attempts"


async def test_the_original_exception_survives_the_retry_wrapper():
    """`reraise=True`, or callers catch tenacity.RetryError and miss the real cause."""

    model = FlakyModel(client_error("ThrottlingException"), fail_times=99)

    with pytest.raises(ClientError) as caught:
        await call_with_retry(model, [])

    assert caught.value.response["Error"]["Code"] == "ThrottlingException"
