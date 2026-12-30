"""Desktop app tests. They need Tkinter and a display, and are skipped without them."""

import pytest

tk = pytest.importorskip("tkinter")

from gui import FONTS, THEMES, ChatWindow  # noqa: E402


@pytest.fixture
def window(engine):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    yield ChatWindow(root, engine)
    root.destroy()


def test_send_and_clear(window):
    window.entry.insert(0, "I have a runny nose")
    window.send()
    window.root.update()
    chat = window.chat.get("1.0", tk.END)
    assert "You: I have a runny nose" in chat
    assert "A cold typically causes" in chat
    assert window.entry.get() == ""

    window.clear()
    assert "runny nose" not in window.chat.get("1.0", tk.END)


def test_blank_message_is_ignored(window):
    before = window.chat.get("1.0", tk.END)
    window.entry.insert(0, "   ")
    window.send()
    assert window.chat.get("1.0", tk.END) == before


def test_every_theme_and_font_applies(window):
    for name in THEMES:
        window.set_theme(name)
    for name in FONTS:
        window.set_font(name)
    window.root.update()
