"""Family 2 — errors a retry cannot fix.

The assertion that matters in every test here is the CALL COUNT. A classifier that
retries everything still raises AccessDeniedException in the end; it just spends the
whole backoff ladder — four attempts and tens of seconds — arriving at the identical
error. Under real throttling that behaviour deepens the outage it is reacting to.
"""

import pytest
from botocore.exceptions import ClientError

from agent import call_with_retry, should_retry
from fakes import FlakyModel, client_error

PERMANENT = [
    "AccessDeniedException",
    "ValidationException",
    "UnrecognizedClientException",
    "ResourceNotFoundException",
]


@pytest.mark.parametrize("code", PERMANENT)
def test_permanent_codes_are_classified_as_permanent(code):
    assert should_retry(client_error(code)) is False


def test_unknown_code_fails_closed():
    """A code nobody has seen before is permanent until proven otherwise.

    Fail-open here means every future AWS error code silently becomes retryable, which
    is how a one-second failure turns into a minute of backoff.
    """

    assert should_retry(client_error("SomeFutureExceptionName")) is False


def test_a_bug_in_our_own_code_is_not_retried():
    """A TypeError is not a service condition. Retrying it hides the stack trace."""

    assert should_retry(TypeError("we passed the wrong argument")) is False


@pytest.mark.parametrize("code", PERMANENT)
async def test_permanent_error_is_raised_on_the_first_attempt(code):
    model = FlakyModel(client_error(code), fail_times=99)

    with pytest.raises(ClientError):
        await call_with_retry(model, [])

    assert model.calls == 1, f"{code} must not be retried; it failed identically every time"
