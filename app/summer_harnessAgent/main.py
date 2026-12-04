from typing import Any
from collections import OrderedDict
from strands.types.exceptions import EventLoopException
from strands.vended_tools import make_web_fetch
from strands_harness.tools import read, write, edit
import asyncio
import threading
from strands.agent.conversation_manager.summarizing_conversation_manager import SummarizingConversationManager
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from harness_runtime import InvocationBudget, LimitExceeded, build_session_agent, make_managed_shell
from model.load import load_model, load_aux_model

app = BedrockAgentCoreApp()
log = app.logger


DEFAULT_SYSTEM_PROMPT = """You are an agent. Keep working until the task is fully resolved before ending your turn. Only stop to ask the user when you are blocked on a decision or information that is genuinely theirs to provide.

# Acting
 - Once you have enough to act on, act. Do not ask for confirmation of steps you can verify yourself, and do not re-derive facts you have already established.
 - Explore before you change anything: understand the surrounding context and conventions, then make changes that fit them.
 - Treat a task as done only when you have verified it, not when it looks plausible. If you cannot verify, say so.

# Tools
 - Prefer the dedicated tool for a job over improvising with a general one.
 - Independent tool calls can be issued together in a single turn; run them in parallel rather than serially.
 - A denied or failed tool call is information: adjust your approach, do not retry it verbatim.
 - `<system-reminder>` tags in messages and tool results are injected by the harness, not the user.

# Safety
 - For actions that are hard to reverse or that reach outside the local environment, confirm first unless you have been explicitly told to proceed. Approval in one context does not carry to the next.
 - Report outcomes faithfully: if something fails, say so with the output; if you skipped a step, say that; when something is done and verified, state it plainly without hedging.

# Context management
When the conversation grows long, older turns may be summarized and large tool results moved out of the immediate context, with a way to retrieve them. Work as if the full history remains available; you do not need to wrap up early or hand off mid-task."""


# Define a collection of tools used by the model
tools = []

_INLINE_FUNCTION_NAMES = set()

# Built-in tools selected by allowedTools.
tools.append(make_managed_shell())
tools.append(read)
tools.append(write)
tools.append(edit)
tools.append(make_web_fetch(mode="markdown"))


def _make_conversation_manager():
    return SummarizingConversationManager(**{"summary_ratio":0.30000001192092896,"preserve_recent_messages":10})

# Reuses one Agent per session_id so each session keeps its own in-process
# conversation history (best-effort; resets on cold start). The cache is bounded
# to 128 sessions with LRU eviction (least-recently-used is dropped and its
# history reset) so a single process serving many sessions cannot leak history
# between them or grow without limit. For durable history, attach a session manager.
def agent_factory():
    cache = OrderedDict()
    def get_or_create_agent(session_id):
        if session_id in cache:
            cache.move_to_end(session_id)
            return cache[session_id]
        if len(cache) >= 128:
            cache.popitem(last=False)
        cache[session_id] = build_session_agent(
            session_id=session_id,
            make_conversation_manager=_make_conversation_manager,
            model=load_model(),
            aux_model=load_aux_model(),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            tools=tools,
        )
        return cache[session_id]
    return get_or_create_agent
get_or_create_agent = agent_factory()


def strip_trailing_tool_use(messages: Any) -> list[dict]:
    """Strip toolUse blocks from the tail until the last message has none."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")

    messages = list(messages)
    while messages:
        last = messages[-1]
        if not isinstance(last, dict):
            raise ValueError("each message must be an object")
        original_content = last.get("content", [])
        if not isinstance(original_content, list) or not all(isinstance(block, dict) for block in original_content):
            raise ValueError("each message content value must be a list of content blocks")

        content = [block for block in original_content if "toolUse" not in block]
        if len(content) == len(original_content):
            break
        if content:
            messages[-1] = {**last, "content": content}
            break
        messages.pop()

    return messages


def _extract_prompt(payload: dict):
    """Accept validated harness messages, tool results, or a plain prompt string."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    if "messages" in payload:
        return strip_trailing_tool_use(payload["messages"])
    if "tool_results" in payload:
        tool_results = payload["tool_results"]
        if not isinstance(tool_results, list) or not all(
            isinstance(tool_result, dict) and isinstance(tool_result.get("toolUseId"), str)
            for tool_result in tool_results
        ):
            raise ValueError("tool_results must contain objects with a toolUseId string")
        return [{"role": "user", "content": [{"toolResult": {
            "toolUseId": tr["toolUseId"],
            "status": tr.get("status", "success"),
            "content": tr.get("content", []),
        }} for tr in tool_results]}]
    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    return prompt


def _has_inline_function_call(messages) -> bool:
    """Return True if messages contains an assistant toolUse for an inline function tool."""
    if not _INLINE_FUNCTION_NAMES or not isinstance(messages, list):
        return False
    for msg in messages:
        if msg.get("role") == "assistant":
            for block in msg.get("content", []):
                if isinstance(block, dict) and block.get("toolUse", {}).get("name") in _INLINE_FUNCTION_NAMES:
                    return True
    return False


def _is_inline_function_call(event: dict) -> bool:
    """Check if a contentBlockStart event is for an inline function tool."""
    if not _INLINE_FUNCTION_NAMES:
        return False
    cbs = event.get("contentBlockStart", {})
    start = cbs.get("start", {})
    tool_use = start.get("toolUse") if isinstance(start, dict) else None
    return tool_use is not None and tool_use.get("name") in _INLINE_FUNCTION_NAMES



@app.entrypoint
async def invoke(payload, context):
    log.info("Invoking Agent.....")


    session_id = getattr(context, "session_id", None) or "default-session"
    agent = get_or_create_agent(session_id)

    prompt = _extract_prompt(payload)


    budget = InvocationBudget()
    cancel_signal = threading.Event()
    timeout_fired = False
    watchdog_task = None
    async def _timeout_watchdog():
        nonlocal timeout_fired
        await asyncio.sleep(3600)
        timeout_fired = True
        cancel_signal.set()
    watchdog_task = asyncio.create_task(_timeout_watchdog())

    try:
        try:
            async for event in agent.stream_async(
                prompt, cancel_signal=cancel_signal, invocation_state={"budget": budget}
            ):
                if not isinstance(event, dict) or "event" not in event:
                    continue
                if "metadata" in event["event"]:
                    # Subagent model calls stream no frames here; their usage follows at the end.
                    budget.streamed(event["event"]["metadata"])
                    yield event
                    continue
                cbs = event["event"].get("contentBlockStart")
                if cbs is not None and not cbs.get("start"):
                    continue
                yield event
        except EventLoopException as e:
            if not isinstance(e.original_exception, LimitExceeded):
                raise
            yield {"event": {"messageStop": {"stopReason": e.original_exception.stop_reason}}}
        else:
            if timeout_fired:
                yield {"event": {"messageStop": {"stopReason": "timeout_exceeded"}}}
    except Exception:
        # A failed invocation still reports the usage its streamed frames did not carry.
        metadata = budget.unstreamed_metadata_event()
        if metadata is not None:
            yield metadata
        raise
    else:
        metadata = budget.unstreamed_metadata_event()
        if metadata is not None:
            yield metadata
    finally:
        if watchdog_task is not None:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass

if __name__ == "__main__":
    app.run()
