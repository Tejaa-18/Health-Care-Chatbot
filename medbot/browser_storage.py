"""Keeps chats in the visitor's browser (localStorage), one entry per chat."""

import streamlit as st

from medbot.history import MAX_CHATS

_JS = """
const PREFIX = "medical-bot:chat:";
let lastClear = null;

const keys = () => Object.keys(localStorage).filter((key) => key.startsWith(PREFIX));
const updated = (key) => {
  try { return JSON.parse(localStorage.getItem(key)).updated || ""; } catch { return ""; }
};

export default function ({ data, setStateValue, setTriggerValue }) {
  try {
    if (data.clear && data.clear !== lastClear) {
      keys().forEach((key) => localStorage.removeItem(key));
      lastClear = data.clear;
    }
    data.deleted.forEach((id) => localStorage.removeItem(PREFIX + id));
    // Read before saving, so a chat started while the page loads isn't sent back twice.
    if (!data.received) {
      setTriggerValue("stored", keys().map((key) => localStorage.getItem(key)));
    }
    if (data.save) localStorage.setItem(PREFIX + data.save.id, data.save.json);
    keys()
      .sort((a, b) => updated(b).localeCompare(updated(a)))
      .slice(data.limit)
      .forEach((key) => localStorage.removeItem(key));
  } catch (error) {
    // Storage is full, or blocked by the browser's privacy settings.
    setStateValue("failed", true);
  }
}
"""

_component = st.components.v2.component("medical_bot_history", js=_JS)


def sync(
    save: dict[str, str] | None, deleted: list[str], clear: str | None, received: bool
) -> tuple[list[str] | None, bool]:
    """Apply changes in the browser. Return its stored chats, once, and whether it failed."""
    result = _component(
        key="browser_history",
        data={
            "save": save,
            "deleted": deleted,
            "clear": clear,
            "received": received,
            "limit": MAX_CHATS,
        },
        on_stored_change=lambda: None,
        on_failed_change=lambda: None,
        height=1,
    )
    return result.stored, bool(result.failed)
