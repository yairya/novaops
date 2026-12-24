"""Error handling for the NovaOps agent (Lesson 11).

Topic 3: retries. Retry only what a retry can fix, and only a few times.
Topic 4: structured output. Repair a bad reply once, then fail loudly.
Topic 5: tool failures. A tool problem becomes a message, never a crash.
"""

from botocore.exceptions import ClientError
from langchain_core.messages import AIMessage, HumanMessage
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

# --- Topic 3: retries ---------------------------------------------------------

# AWS error codes that mean "busy right now", not "never".
TRANSIENT_CODES = {
    "ThrottlingException",          # too many requests, slow down
    "ServiceUnavailableException",  # service briefly down
    "InternalServerException",      # AWS-side hiccup
    "ModelTimeoutException",        # model took too long this time
}

MAX_ATTEMPTS = 4  # 1 call + 3 retries, then give up


def should_retry(exc: BaseException) -> bool:
    """True only for errors that may succeed if we try again."""

    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code in TRANSIENT_CODES  # unknown code -> False (fail closed)
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True  # the network dropped; the service may be fine
    return False  # our own bugs (TypeError...) and everything else


async def call_with_retry(model, messages):
    """Call the model; retry temporary errors with growing waits."""

    async for attempt in AsyncRetrying(
        retry=retry_if_exception(should_retry),
        stop=stop_after_attempt(MAX_ATTEMPTS),
        wait=wait_exponential_jitter(multiplier=0.5, max=4),
        reraise=True,  # give the caller the real AWS error, not RetryError
    ):
        with attempt:
            return await model.ainvoke(messages)


# --- Topic 4: structured output -----------------------------------------------

MAX_REPAIRS = 1  # one re-ask is worth a model call; more is a loop


class StructuredOutputError(Exception):
    """The model's reply never fit the schema, even after repair."""


async def parse_with_repair(model, messages, schema):
    """Ask for `schema`; if the reply doesn't parse, ask again once; then raise.

    `model` is `llm.with_structured_output(schema, include_raw=True)`, so each
    call returns {"raw": AIMessage, "parsed": object or None, "parsing_error": ...}.
    """

    messages = list(messages)
    for _ in range(1 + MAX_REPAIRS):
        result = await call_with_retry(model, messages)
        if result["parsed"] is not None:
            return result["parsed"]

        # Show the model its own broken reply and what was wrong with it.
        raw_text = str(result["raw"].content)
        messages += [
            AIMessage(content=raw_text),
            HumanMessage(
                content=(
                    f"Your reply did not match the {schema.__name__} schema "
                    f"({result['parsing_error']}). Reply again with valid output only."
                )
            ),
        ]

    # Never fall back silently: name what failed and show what came back.
    raise StructuredOutputError(
        f"{schema.__name__} failed to parse after {1 + MAX_REPAIRS} attempts; "
        f"last raw reply: {raw_text[:200]!r}"
    )


# --- Topic 5: tool failures at the MCP boundary ------------------------------

MAX_TOOL_RESULT_CHARS = 4_000  # bigger results would flood the conversation history


async def safe_tool_result(tool, args: dict) -> str:
    """Run one tool; always return text the model can read. Never crash the agent."""

    # 1. Check the arguments before the tool runs (cheap, and nothing downstream breaks).
    missing = [name for name, value in args.items() if value is None]
    if missing:
        return f"ERROR: invalid arguments for {tool.name}: {missing} must not be empty."

    # 2. Run the tool; a failure becomes a message, not a traceback.
    try:
        result = await tool.ainvoke(args)
    except Exception as exc:
        return f"ERROR: tool {tool.name} failed: {type(exc).__name__}: {exc}"

    # 3. "Nothing found" must look different from "the lookup broke".
    text = str(result)
    if text == "":
        return f"NO RESULTS: {tool.name} ran fine and found nothing."

    # 4. Cut huge results, and say so.
    if len(text) > MAX_TOOL_RESULT_CHARS:
        cut = len(text) - MAX_TOOL_RESULT_CHARS
        return text[:MAX_TOOL_RESULT_CHARS] + f"\n...[truncated {cut} characters]"
    return text