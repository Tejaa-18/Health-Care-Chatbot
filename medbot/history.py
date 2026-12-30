"""Past conversations, as plain data that the web app keeps in the user's own browser.

Nothing here touches the server's disk. The app has no accounts, so anything stored on
the server could be shown to the wrong person.
"""

import json
import uuid
from datetime import UTC, datetime

from medbot.engine import Reply

MAX_CHATS = 50
MAX_STORED_LENGTH = 2_000_000
TITLE_LENGTH = 42
KINDS = {"answer", "fallback", "emergency", "crisis"}

Message = tuple[str, str | Reply]


def new_chat() -> dict:
    return {"id": uuid.uuid4().hex, "updated": "", "messages": []}


def touch(chat: dict) -> None:
    chat["updated"] = datetime.now(UTC).isoformat(timespec="seconds")


def title(chat: dict) -> str:
    text = next((content for role, content in chat["messages"] if role == "user"), "New chat")
    text = " ".join(text.split())
    return text if len(text) <= TITLE_LENGTH else text[: TITLE_LENGTH - 1].rstrip() + "…"


def dump(chat: dict) -> str:
    """Turn a chat into JSON for the browser."""
    messages = [
        {"role": role, "text": content}
        if isinstance(content, str)
        else {
            "role": role,
            "text": content.text,
            "kind": content.kind,
            "sources": content.sources,
            "details": content.details,
        }
        for role, content in chat["messages"]
    ]
    record = {"id": chat["id"], "updated": chat["updated"], "messages": messages}
    return json.dumps(record, ensure_ascii=False)


def _load_message(item: dict) -> Message:
    role, text = item["role"], item["text"]
    if not isinstance(text, str) or role not in ("user", "assistant"):
        raise ValueError("not a message")
    if role == "user":
        return role, text
    if item["kind"] not in KINDS:
        raise ValueError("unknown kind of reply")
    sources = tuple((str(name), str(url)) for name, url in item.get("sources", []))
    if not all(url.startswith("https://") for _, url in sources):
        raise ValueError("unexpected link")
    return role, Reply(text, item["kind"], sources=sources, details=str(item.get("details", "")))


def load(stored: object) -> list[dict]:
    """Read chats sent back by the browser, newest first. Damaged ones are skipped."""
    if not isinstance(stored, list) or sum(len(str(item)) for item in stored) > MAX_STORED_LENGTH:
        return []
    chats = []
    for item in stored:
        try:
            record = json.loads(item)
            datetime.fromisoformat(record["updated"])
            messages = [_load_message(message) for message in record["messages"]]
            chat_id = uuid.UUID(record["id"]).hex
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if messages:
            chats.append({"id": chat_id, "updated": record["updated"], "messages": messages})
    return sorted(chats, key=lambda chat: chat["updated"], reverse=True)[:MAX_CHATS]
