"""Offline stand-ins for everything the agent talks to.

Copy this file next to the tests that use it. Every fake here is deliberately dumb: it
records what it was asked and replays what you told it to. The intelligence belongs in
the test, not in the fake.

Nothing in this module imports boto3's network path, starts an MCP server, or exports to
Langfuse — the whole suite runs with no credentials, so the loop can afford to run it on
every iteration.
"""

from __future__ import annotations

from typing import Any

from botocore.exceptions import ClientError
from langchain_core.messages import AIMessage


# --- service errors ---------------------------------------------------------

def client_error(code: str, message: str = "simulated") -> ClientError:
    """A real botocore ClientError with the error code you asked for.

    Real, not a mock: retry classifiers reach into `exc.response["Error"]["Code"]`, so a
    stub that only *looks* like a ClientError passes tests that the live SDK would fail.
    """

    return ClientError(
        {"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": 500}},
        "Converse",
    )


class FlakyModel:
    """Raises `error` for the first `fail_times` calls, then returns `then`.

    `calls` is the assertion that matters. A classifier that retries a permanent error
    still raises it in the end — the count is what tells you whether it retried.
    """

    def __init__(self, error: BaseException, fail_times: int = 1, then: Any = None):
        self.error = error
        self.fail_times = fail_times
        self.then = then if then is not None else AIMessage(content="recovered")
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return self.then

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema, **_kwargs):
        return self


# --- structured output ------------------------------------------------------

class FakeStructuredModel:
    """Mimics `.with_structured_output(Schema, include_raw=True)`.

    That call returns a dict — `{"raw", "parsed", "parsing_error"}` — and `parsed` is
    None on every parse failure. Pass `parsed=None` with a `raw` string to reproduce
    malformed, truncated, wrong-enum and missing-field output; they are indistinguishable
    to the caller, which is exactly the point.
    """

    def __init__(self, parsed: Any = None, raw: str = "", parsing_error: Exception | None = None):
        self.parsed = parsed
        self.raw = raw
        self.parsing_error = parsing_error
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs) -> dict:
        self.calls += 1
        return {
            "raw": AIMessage(content=self.raw),
            "parsed": self.parsed,
            "parsing_error": self.parsing_error,
        }

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema, **_kwargs):
        return self


class RepairableStructuredModel:
    """Fails to parse `fail_times` times, then succeeds — for testing repair budgets.

    A correct implementation repairs a bounded number of times. Assert `calls`: repairing
    forever is the same bug as not repairing at all, just slower.
    """

    def __init__(self, good: Any, fail_times: int = 1, raw: str = '{"broken": '):
        self.good = good
        self.fail_times = fail_times
        self.raw = raw
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs) -> dict:
        self.calls += 1
        if self.calls <= self.fail_times:
            return {"raw": AIMessage(content=self.raw), "parsed": None, "parsing_error": ValueError("bad json")}
        return {"raw": AIMessage(content="ok"), "parsed": self.good, "parsing_error": None}


# --- answers and tool calls -------------------------------------------------

class ScriptedModel:
    """Returns the supplied messages in order, then repeats the last one.

    Use it to script a whole turn: an AIMessage with `tool_calls` followed by a plain
    AIMessage is one tool round-trip. Repeat the tool-calling message forever and you
    have a runaway loop, which is how you test the recursion cap.
    """

    def __init__(self, *messages: AIMessage):
        self.messages = list(messages) or [AIMessage(content="")]
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs) -> AIMessage:
        index = min(self.calls, len(self.messages) - 1)
        self.calls += 1
        return self.messages[index]

    def bind_tools(self, _tools):
        return self


def tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> AIMessage:
    """An AIMessage carrying one tool call, shaped the way LangChain emits it."""

    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}],
    )


# --- tools ------------------------------------------------------------------

class FakeTool:
    """One MCP-style tool. Give it a `result`, or a `raises` to blow up with."""

    def __init__(self, name: str, result: Any = "ok", raises: BaseException | None = None):
        self.name = name
        self.description = f"fake {name}"
        self.result = result
        self.raises = raises
        self.calls: list[dict] = []

    async def ainvoke(self, args: dict, *_a, **_kw):
        self.calls.append(args)
        if self.raises is not None:
            raise self.raises
        return self.result


class FailingToolLoader:
    """A tool loader that cannot reach the MCP server.

    The failure mode worth testing is not the exception — it is the tempting `except:
    return []` that turns an unreachable server into an agent that answers operational
    questions with no tools and full confidence.
    """

    def __init__(self, error: BaseException | None = None):
        self.error = error or ConnectionError("MCP server unreachable")

    async def __call__(self):
        raise self.error


OVERSIZED_RESULT = "x" * 400_000
