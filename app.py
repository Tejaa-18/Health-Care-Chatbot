"""MedBot web app: ``streamlit run app.py``."""

import re

import streamlit as st

from medbot import ChatEngine, Reply
from medbot.engine import MAX_MESSAGE_LENGTH, ModelError
from medbot.safety import CRISIS_NUMBER, EMERGENCY_NUMBER

SUGGESTIONS = [
    "What are the symptoms of diabetes?",
    "How do I look after a cold?",
    "How can I bring down a fever?",
    "What triggers asthma?",
]
AVATARS = {"user": ":material/person:", "assistant": ":material/health_and_safety:"}


@st.cache_resource(show_spinner="Starting MedBot...")
def load_engine() -> ChatEngine:
    return ChatEngine.load()


def escape_markdown(text: str) -> str:
    """Show what the user typed literally, instead of as links, images or headings."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", text)


def ask(message: str) -> None:
    """Add a message and its reply to the conversation."""
    history = st.session_state.history
    history.append(("user", message))
    history.append(("assistant", load_engine().respond(message)))


def render_reply(reply: Reply) -> None:
    if reply.kind in ("emergency", "crisis"):
        st.error(reply.text, icon=":material/emergency:")
        return
    st.markdown(reply.text)
    if reply.sources:
        links = " · ".join(f"[{title}]({url})" for title, url in reply.sources)
        st.caption(f"More information: {links}")


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("Need urgent help?")
        st.markdown(
            f"**{EMERGENCY_NUMBER}** for any emergency\n\n"
            f"**{CRISIS_NUMBER}** for free mental health support (Tele-MANAS)"
        )
        st.caption("These are Indian numbers. Elsewhere, call your local emergency number.")
        st.divider()
        st.subheader("What MedBot covers")
        st.markdown("Colds, fever, diabetes, depression and asthma")
        st.divider()
        st.button(
            "New conversation",
            icon=":material/refresh:",
            use_container_width=True,
            disabled=not st.session_state.history,
            on_click=st.session_state.history.clear,
        )
        st.caption("MedBot doesn't save your messages. They are cleared when you close the page.")


def main() -> None:
    st.set_page_config(
        page_title="MedBot: health information assistant",
        page_icon=":material/health_and_safety:",
    )
    st.session_state.setdefault("history", [])

    try:
        load_engine()
    except ModelError as error:
        st.error(f"MedBot can't start. {error}")
        st.stop()

    st.title("MedBot")
    st.markdown("Clear, sourced information about common health conditions.")
    st.caption(
        "General information only, not a diagnosis or a replacement for a doctor. "
        f"In an emergency, call {EMERGENCY_NUMBER}."
    )

    message = st.chat_input("Describe a symptom or ask a question", max_chars=MAX_MESSAGE_LENGTH)
    if message and message.strip():
        ask(message.strip())

    if not st.session_state.history:
        st.markdown("##### Try asking")
        columns = st.columns(2)
        for index, suggestion in enumerate(SUGGESTIONS):
            columns[index % 2].button(
                suggestion, use_container_width=True, on_click=ask, args=(suggestion,)
            )

    for role, content in st.session_state.history:
        with st.chat_message(role, avatar=AVATARS[role]):
            if role == "user":
                st.markdown(escape_markdown(content))
            else:
                render_reply(content)

    render_sidebar()


if __name__ == "__main__":
    main()
