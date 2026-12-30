"""Medical Bot web app: ``streamlit run app.py``."""

import re
import uuid
from datetime import UTC, datetime

import streamlit as st

from medbot import ChatEngine, Reply, browser_storage, history, photo
from medbot.engine import MAX_MESSAGE_LENGTH, ModelError
from medbot.safety import CRISIS_NUMBER, EMERGENCY_NUMBER

SUGGESTIONS = [
    "What are the symptoms of typhoid?",
    "How do I treat ringworm?",
    "How can I lower high blood pressure?",
    "What should I do after a dog bite?",
]
AVATARS = {"user": ":material/person:", "assistant": ":material/health_and_safety:"}
CHAT, PHOTO = "Chat", "Photo check"


@st.cache_resource(show_spinner="Starting Medical Bot...")
def load_engine() -> ChatEngine:
    return ChatEngine.load()


def escape_markdown(text: str) -> str:
    """Show what the user typed literally, instead of as links, images or headings."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", text)


# Conversations


def add_exchange(message: str, reply: Reply) -> None:
    """Add a message and its reply to the current chat, and list the chat in the history."""
    state = st.session_state
    state.chat["messages"] += [("user", message), ("assistant", reply)]
    history.touch(state.chat)
    others = [chat for chat in state.chats if chat["id"] != state.chat["id"]]
    state.chats = [state.chat, *others][: history.MAX_CHATS]


def ask(message: str) -> None:
    add_exchange(message, load_engine().respond(message))


def send_message() -> None:
    # A callback, because loading the chat history can restart the page before it is drawn.
    message = (st.session_state.message or "").strip()
    if message:
        ask(message)


def start_chat() -> None:
    st.session_state.chat = history.new_chat()
    st.session_state.view = CHAT


def open_chat(chat: dict) -> None:
    st.session_state.chat = chat
    st.session_state.view = CHAT


def delete_chat(chat: dict) -> None:
    state = st.session_state
    state.deleted.append(chat["id"])
    state.chats = [other for other in state.chats if other["id"] != chat["id"]]
    if state.chat["id"] == chat["id"]:
        state.chat = history.new_chat()


def delete_all_chats() -> None:
    st.session_state.chats = []
    st.session_state.chat = history.new_chat()
    st.session_state.clear_token = uuid.uuid4().hex


def sync_history() -> None:
    """Save the current chat in the browser, and pick up earlier ones on the first visit."""
    state = st.session_state
    chat = state.chat
    save = {"id": chat["id"], "json": history.dump(chat)} if chat["messages"] else None
    stored, failed = browser_storage.sync(save, state.deleted, state.clear_token, state.received)
    state.storage_failed = failed
    if stored is not None and not state.received:
        state.received = True
        known = {chat["id"] for chat in state.chats} | set(state.deleted)
        state.chats += [chat for chat in history.load(stored) if chat["id"] not in known]
        st.rerun()


# Pages


def render_reply(reply: Reply) -> None:
    # A dollar sign or tilde in medical text isn't a formula or strikethrough.
    text, details = (
        part.replace("$", r"\$").replace("~", r"\~") for part in (reply.text, reply.details)
    )
    if reply.kind in ("emergency", "crisis"):
        st.error(text, icon=":material/emergency:")
        if details:
            st.markdown(details)
    else:
        st.markdown(text)
    if reply.sources:
        links = " · ".join(f"[{title}]({url})" for title, url in reply.sources)
        st.caption(f"More information: {links}")


def render_chat() -> None:
    st.chat_input(
        "Ask about any condition or symptom",
        max_chars=MAX_MESSAGE_LENGTH,
        key="message",
        on_submit=send_message,
    )

    messages = st.session_state.chat["messages"]
    if not messages:
        st.markdown("##### Try asking")
        columns = st.columns(2)
        for index, suggestion in enumerate(SUGGESTIONS):
            columns[index % 2].button(suggestion, width="stretch", on_click=ask, args=(suggestion,))

    for role, content in messages:
        with st.chat_message(role, avatar=AVATARS[role]):
            if role == "user":
                st.markdown(escape_markdown(content))
            else:
                render_reply(content)

    if messages and messages[-1][1].suggestions:
        with st.container(horizontal=True):
            for name in messages[-1][1].suggestions:
                st.button(name, on_click=ask, args=(f"Tell me about {name}",))


def render_photo_check() -> None:
    st.markdown(
        "Add a photo of a skin or eye problem and answer a few questions. You'll get the "
        "conditions that fit your answers best, what to do, and a summary to show a doctor."
    )
    st.info(
        "Medical Bot can't read photos. Your answers decide the result. The photo helps you "
        "answer, and goes into the summary for the doctor.",
        icon=":material/info:",
    )
    upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=10)
    picture = None
    if upload:
        try:
            picture = photo.prepare(upload.getvalue())
        except photo.PhotoError as error:
            st.error(str(error))
        else:
            st.image(picture.jpeg, caption="Look at this while you answer", width=360)
            for tip in picture.tips:
                st.warning(tip, icon=":material/photo_camera:")
    st.caption(
        "Your photo isn't saved or added to your chat history. It is removed when you close the "
        "page. Please don't include a face unless that's where the problem is."
    )

    answers: set[str] = set()
    with st.form("photo_check", border=False):
        for name, (question, options) in photo.QUESTIONS.items():
            if name in ("emergency", "urgent"):
                st.markdown(f"**{question}**")
                answers.update(k for k, label in options.items() if st.checkbox(label, key=k))
            else:
                answers.update(
                    st.pills(
                        f"**{question}** Choose all that apply.",
                        list(options),
                        format_func=options.get,
                        selection_mode="multi",
                        key=f"photo_{name}",
                    )
                )
        submitted = st.form_submit_button("See what it could be", type="primary")

    if submitted:
        if not answers.intersection({*photo.LOOKS, "numb", *photo.EMERGENCY_SIGNS}):
            st.session_state.result = None
            st.warning("Choose at least one answer under “What does it look like?”")
        else:
            reply = photo.assess(load_engine().library, answers)
            add_exchange(photo.summarize(answers), reply)
            summary = photo.report(picture, answers, reply, datetime.now(UTC))
            st.session_state.result = (reply, summary)

    if st.session_state.result:
        reply, summary = st.session_state.result
        with st.container(border=True):
            render_reply(reply)
            st.download_button(
                "Download summary for a doctor",
                summary,
                file_name="photo-check-summary.html",
                mime="text/html",
                icon=":material/download:",
                on_click="ignore",
            )


def render_sidebar() -> None:
    state = st.session_state
    with st.sidebar:
        st.button(
            "New chat", icon=":material/add:", type="primary", width="stretch", on_click=start_chat
        )
        st.markdown(
            f"**{EMERGENCY_NUMBER}** for any emergency\n\n"
            f"**{CRISIS_NUMBER}** for free mental health support (Tele-MANAS)"
        )
        st.caption("These are Indian numbers. Elsewhere, call your local emergency number.")
        st.divider()

        st.subheader("Chat history")
        if not state.chats:
            st.caption("Your past chats will appear here.")
        for chat in state.chats:
            name = history.title(chat)
            open_column, delete_column = st.columns([5, 1], vertical_alignment="center")
            open_column.button(
                escape_markdown(name),
                key=f"open_{chat['id']}",
                width="stretch",
                type="secondary" if chat["id"] == state.chat["id"] else "tertiary",
                on_click=open_chat,
                args=(chat,),
            )
            delete_column.button(
                "",
                icon=":material/delete:",
                key=f"delete_{chat['id']}",
                type="tertiary",
                help=f"Delete “{escape_markdown(name)}”",
                on_click=delete_chat,
                args=(chat,),
            )
        if state.storage_failed:
            st.warning("Your browser isn't letting this page save chats. They'll be lost on exit.")
        else:
            st.caption(
                "Chats are saved in this browser only, not on our server. On a shared computer, "
                "delete them when you finish."
            )
        if state.chats:
            with st.popover("Delete all chats", width="stretch"):
                st.write("This can't be undone.")
                st.button("Delete all", type="primary", on_click=delete_all_chats)


def main() -> None:
    st.set_page_config(
        page_title="Medical Bot: health information assistant",
        page_icon=":material/health_and_safety:",
    )
    for name, value in {
        "chats": [],
        "deleted": [],
        "clear_token": None,
        "received": False,
        "storage_failed": False,
        "result": None,
        "view": CHAT,
    }.items():
        st.session_state.setdefault(name, value)
    if "chat" not in st.session_state:
        st.session_state.chat = history.new_chat()

    try:
        load_engine()
    except ModelError as error:
        st.error(f"Medical Bot can't start. {error}")
        st.stop()

    st.title("Medical Bot")
    st.caption(
        "General information only, not a diagnosis or a replacement for a doctor. "
        f"In an emergency, call {EMERGENCY_NUMBER}."
    )
    st.segmented_control(
        "View", [CHAT, PHOTO], key="view", required=True, label_visibility="collapsed"
    )
    if st.session_state.view == PHOTO:
        render_photo_check()
    else:
        render_chat()
    render_sidebar()
    sync_history()


if __name__ == "__main__":
    main()
