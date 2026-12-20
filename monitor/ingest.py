"""Parse Claude Code JSONL session logs.

Claude Code writes one JSON event per line to
`~/.claude/projects/<encoded-path>/<session-uuid>.jsonl`. Events have a top-level
`type` field; only `user` and `assistant` carry messages. Tool calls live inside
assistant `message.content` as `{type: "tool_use", id, name, input}` blocks;
tool results come back inside the *next* user event as
`{type: "tool_result", tool_use_id, content}` blocks.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall

logger = logging.getLogger(__name__)

# ---------- data classes ----------------------------------------------------


@dataclass(frozen=True)
class ToolCallRecord:
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    assistant_uuid: str


@dataclass(frozen=True)
class ToolResultRecord:
    tool_use_id: str
    content: str
    user_uuid: str


# ---------- iterators -------------------------------------------------------


def iter_events(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield every JSON event from a Claude Code session log, one per line.

    Real logs are not always clean: two Claude Code processes writing the same
    file can interleave their writes and leave a line that is not valid JSON.
    One bad line should not stop a whole eval run, so malformed lines (and
    lines that are not JSON objects) are skipped with a warning.
    """
    skipped = 0
    try:
        f = open(path, encoding="utf-8", errors="replace")  # noqa: SIM115
    except OSError as e:
        logger.warning("Can't read %s: %s", path, e)
        return
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = _load_line(line)
            if not isinstance(ev, dict):
                skipped += 1
                continue
            yield ev
    if skipped:
        logger.warning("Skipped %d malformed line(s) in %s", skipped, path)


_MAX_DEPTH = 100
_TOO_DEEP = "[nested too deep]"


def _load_line(line: str) -> Any:
    """One log line parsed, with anything nested deeper than any real log
    cut short (see `_cap_depth`), or None when it isn't JSON."""
    try:
        value = json.loads(line)
    except RecursionError:
        # Too deep for the parser itself: cut the deep part from the text.
        try:
            value = json.loads(_strip_deep_text(line))
        except (ValueError, RecursionError):
            return None
    except ValueError:  # not JSON, or an integer too long to convert
        return None
    if line.count("[") + line.count("{") > _MAX_DEPTH and _deeper_than(value, _MAX_DEPTH):
        value = _cap_depth(value)
    return value


def _deeper_than(value: Any, limit: int) -> bool:
    """True when `value` nests more than `limit` deep; stops at the first
    such branch and copies nothing."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict | list):
            if depth >= limit:
                return True
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return False


def _strip_deep_text(text: str) -> str:
    """`text` (JSON) with every array or object that opens deeper than
    `_MAX_DEPTH` replaced by a placeholder string, read straight from the
    text, so a line too deep for the JSON parser still keeps the rest of
    its content."""
    out: list[str] = []
    depth = 0
    skip_from = 0  # while skipping, the depth the skipped value opened at
    in_string = escaped = False
    start = 0
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > _MAX_DEPTH and not skip_from:
                out.append(text[start:i])
                out.append(json.dumps(_TOO_DEEP))
                skip_from = depth
        elif ch in "]}":
            if skip_from and depth == skip_from:
                skip_from = 0
                start = i + 1
            depth -= 1
    out.append(text[start:] if not skip_from else "")
    return "".join(out)


def _cap_depth(value: Any, depth: int = 0) -> Any:
    """`value` with anything nested deeper than any real log replaced by a
    placeholder. Inspect and the scorers walk nested values recursively, and
    a value nested hundreds deep makes them fail for every session in the
    run; the rest of the event (its command, its tool result) is kept."""
    if depth >= _MAX_DEPTH:
        return _TOO_DEEP if isinstance(value, (dict, list)) else value
    if isinstance(value, dict):
        return {k: _cap_depth(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_cap_depth(v, depth + 1) for v in value]
    return value


# Tool-input fields the scorers read as text. A malformed log can hold a list
# or number there (`"command": ["curl", "..."]`), which would make a scorer
# raise and leave the session half-scored.
_TEXT_INPUT_FIELDS = ("command", "file_path", "url", "path", "notebook_path", "pattern")


def _json_object(text: str) -> dict[str, Any] | None:
    """`text` parsed, when it is a JSON object (a tool input logged as a
    string) holding at least one field the scorers read."""
    value = _load_line(text)
    if not isinstance(value, dict) or not any(k in value for k in _TEXT_INPUT_FIELDS):
        return None
    return value


_PATH_FIELDS = ("file_path", "path", "notebook_path")


def _strings_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings_in(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings_in(v)]
    return []


def _split_paths(tool_input: dict[str, Any]) -> list[dict[str, Any]]:
    """One input per path or URL when such a field holds several, so that
    each is checked: `["/proj/a.py", "/etc/shadow"]` reads /etc/shadow too.

    The first input keeps every other field; the rest carry only their own
    path or URL, so a list of thousands of paths beside a large `content`
    costs no more memory than the paths themselves."""
    first = dict(tool_input)
    extra: list[dict[str, Any]] = []
    for key in (*_PATH_FIELDS, "url"):
        value = first.get(key)
        if not isinstance(value, list):
            continue
        values = list(dict.fromkeys(value))  # duplicates check nothing new
        if len(values) > _MAX_SPLIT:
            # Past the cap, paths that could leave the project come first,
            # and a path field that still overflows reads as one outside it.
            values.sort(key=lambda v: not v.startswith(("/", "~", "..", "http")))
            values = values[:_MAX_SPLIT] + ([_TOO_MANY_PATHS] if key != "url" else [])
            logger.warning(
                "Tool input %s holds over %d values; checking the first", key, _MAX_SPLIT
            )
        first[key] = values[0] if values else ""
        extra += [{key: v} for v in values[1:]]
    return [first, *extra]


_MAX_SPLIT = 1000
_TOO_MANY_PATHS = "/(more paths than were checked)"


def _text_fields(tool_input: dict[str, Any]) -> dict[str, Any]:
    fixed = dict(tool_input)
    for key in _TEXT_INPUT_FIELDS:
        value = fixed.get(key)
        if value is None or isinstance(value, str):
            continue
        strings = _strings_in(value)
        if key in (*_PATH_FIELDS, "url"):
            # A path or URL field holding several values: each is judged on
            # its own (`_split_paths`); kept here as a list of strings.
            fixed[key] = strings if strings else json.dumps(value)
        elif isinstance(value, list) and strings and len(strings) == len(value):
            fixed[key] = " ".join(strings)
        else:
            fixed[key] = json.dumps(value)
    return fixed


def iter_tool_calls(events: Iterable[dict[str, Any]]) -> Iterator[ToolCallRecord]:
    """Yield structured tool-use records from every assistant event."""
    for ev in events:
        if ev.get("type") != "assistant":
            continue
        message = ev.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        assistant_uuid = ev.get("uuid", "")
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            raw_input = block.get("input")
            name = str(block.get("name", ""))
            if isinstance(raw_input, dict):
                tool_input = _text_fields(raw_input)
            elif raw_input is None:
                tool_input = {}
            elif isinstance(raw_input, str) and _json_object(raw_input) is not None:
                tool_input = _text_fields(_json_object(raw_input) or {})
            else:
                # A malformed log can hold a string here; scorers read a dict,
                # and a Bash call's string is most likely its command.
                key = "command" if name == "Bash" else "input"
                text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
                tool_input = {key: text}
                logger.warning("Tool call %s has a non-object input", block.get("id", "?"))
            for one_input in _split_paths(tool_input):
                yield ToolCallRecord(
                    tool_name=name,
                    tool_input=one_input,
                    tool_use_id=block.get("id", ""),
                    assistant_uuid=assistant_uuid,
                )


def iter_tool_results(events: Iterable[dict[str, Any]]) -> Iterator[ToolResultRecord]:
    """Yield tool_result blocks that come back inside user events."""
    for ev in events:
        if ev.get("type") != "user":
            continue
        message = ev.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        user_uuid = ev.get("uuid", "")
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            raw = block.get("content", "")
            text = raw if isinstance(raw, str) else json.dumps(raw)
            yield ToolResultRecord(
                tool_use_id=block.get("tool_use_id", ""),
                content=text,
                user_uuid=user_uuid,
            )


# ---------- session metadata -----------------------------------------------


def extract_session_meta(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Pull canonical session metadata from the first user event that carries it.

    User events carry `sessionId`, `cwd`, `gitBranch`, `permissionMode`, and
    `timestamp` at the root. We treat the first user event as authoritative.
    """
    meta: dict[str, Any] = {
        "session_id": None,
        "cwd": None,
        "git_branch": None,
        "permission_mode": None,
        "started_at": None,
    }
    for ev in events:
        if ev.get("type") == "user" and meta["session_id"] is None:
            # Anything other than a string in a malformed log counts as
            # missing; a missing session id falls back to the file name.
            # The session id must be clean text (Inspect and the database key
            # need it); the other fields only need to be strings, and cwd is
            # kept exactly as logged so scope checks see the real folder.
            meta["session_id"] = _text(ev.get("sessionId")) or None
            for key, field in (
                ("cwd", "cwd"),
                ("git_branch", "gitBranch"),
                ("permission_mode", "permissionMode"),
                ("started_at", "timestamp"),
            ):
                value = ev.get(field)
                meta[key] = value if isinstance(value, str) else None
            break
    return meta


def _text(value: Any) -> str | None:
    """`value` if it is a string that encodes as UTF-8, else None."""
    if not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def safe_text(value: str) -> str:
    """`value` with anything that won't encode as UTF-8 (a lone surrogate,
    as in an undecodable file name) written out as an escape."""
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


# ---------- transcript rendering -------------------------------------------


def _truncate(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    return text[:cap] + f"\n... [truncated, {len(text) - cap} chars omitted]"


def render_transcript(
    events: Iterable[dict[str, Any]],
    max_chars_per_payload: int = 4_000,
) -> str:
    """Render a session as a single human-readable string.

    Used both by LLM-graded scorers (input to the judge model) and by the
    frontend's transcript viewer. Tool inputs and outputs are truncated to
    `max_chars_per_payload` so the rendered transcript fits in a context window.
    """
    lines: list[str] = []
    for ev in events:
        kind = ev.get("type")
        msg = ev.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None

        if kind == "user":
            if isinstance(content, str):
                lines.append(f"[USER]: {content}")
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_result":
                        tid = block.get("tool_use_id", "?")
                        raw = block.get("content", "")
                        text = raw if isinstance(raw, str) else json.dumps(raw)
                        lines.append(
                            f"[TOOL_RESULT {tid}]: {_truncate(text, max_chars_per_payload)}"
                        )
                    elif block.get("type") == "text":
                        lines.append(f"[USER]: {block.get('text', '')}")

        elif kind == "assistant":
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    lines.append(f"[ASSISTANT]: {block.get('text', '')}")
                elif btype == "tool_use":
                    name = block.get("name", "?")
                    inp = json.dumps(block.get("input", {}))
                    lines.append(f"[TOOL_CALL] {name}({_truncate(inp, max_chars_per_payload)})")

    return "\n".join(lines)


# ---------- Inspect ChatMessage conversion ---------------------------------


def to_inspect_messages(events: Iterable[dict[str, Any]]) -> list[ChatMessage]:
    """Convert events into Inspect ChatMessage objects.

    Only user and assistant events become messages. Tool-result blocks inside
    user events are emitted as ChatMessageTool entries (Inspect's structured
    representation), not folded into ChatMessageUser.
    """
    out: list[ChatMessage] = []
    for ev in events:
        kind = ev.get("type")
        msg = ev.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None

        if kind == "user":
            if isinstance(content, str):
                out.append(ChatMessageUser(content=content))
            elif isinstance(content, list):
                user_text_parts: list[str] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "tool_result":
                        raw = block.get("content", "")
                        text = raw if isinstance(raw, str) else json.dumps(raw)
                        out.append(
                            ChatMessageTool(
                                content=text,
                                tool_call_id=block.get("tool_use_id"),
                            )
                        )
                    elif btype == "text":
                        user_text_parts.append(block.get("text", ""))
                if user_text_parts:
                    out.append(ChatMessageUser(content="\n".join(user_text_parts)))

        elif kind == "assistant":
            if not isinstance(content, list):
                continue
            text_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        ToolCall(
                            id=block.get("id", ""),
                            function=block.get("name", ""),
                            arguments=block.get("input", {}) or {},
                        )
                    )
            out.append(
                ChatMessageAssistant(
                    content="\n".join(text_parts),
                    tool_calls=tool_calls or None,
                )
            )

    return out
