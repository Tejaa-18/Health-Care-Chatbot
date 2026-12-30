import pytest
from streamlit.testing.v1 import AppTest

from medbot.paths import ROOT


@pytest.fixture
def app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    return app


def texts(app):
    return [element.value for element in app.markdown]


def test_chat_clear_and_chat_again(app):
    app.chat_input[0].set_value("I have a runny nose").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any("A cold typically causes" in text for text in texts(app))

    next(b for b in app.button if b.label == "New chat").click().run()
    assert not app.exception
    assert len(app.chat_message) == 0

    app.chat_input[0].set_value("hello").run()
    assert not app.exception
    assert len(app.chat_message) == 2


def test_suggestion_buttons_get_a_real_answer(app):
    from app import SUGGESTIONS as labels

    assert labels
    for label in labels:
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception
        assert app.session_state.chat["messages"][-1][1].kind == "answer"
        next(b for b in app.button if b.label == "New chat").click().run()


def test_emergency_is_highlighted(app):
    app.chat_input[0].set_value("I have chest pain").run()
    assert "112" in app.error[0].value


def test_user_text_is_shown_literally(app):
    app.chat_input[0].set_value("<b>hi</b> ![x](http://example.com/x.png)").run()
    assert not app.exception
    shown = app.chat_message[0].markdown[0].value
    assert "<b>" not in shown and "![" not in shown


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_past_chats_can_be_reopened_and_deleted(app):
    app.chat_input[0].set_value("what is malaria").run()
    button(app, "New chat").click().run()
    app.chat_input[0].set_value("what is typhoid").run()
    assert [len(chat["messages"]) for chat in app.session_state.chats] == [2, 2]

    button(app, "what is malaria").click().run()
    assert "Malaria" in app.chat_message[1].markdown[0].value

    app.button(key=f"delete_{app.session_state.chat['id']}").click().run()
    assert not app.exception
    assert len(app.chat_message) == 0
    assert len(app.session_state.chats) == 1

    button(app, "Delete all").click().run()
    assert not app.session_state.chats


def test_suggestions_can_be_chosen(app):
    app.chat_input[0].set_value("maleria").run()
    button(app, "Malaria").click().run()
    assert not app.exception
    assert "Malaria" in app.chat_message[-1].markdown[0].value


def test_photo_check(app):
    app.segmented_control(key="view").set_value("Photo check").run()
    assert not app.exception
    submit = "See what it could be"
    button(app, submit).click().run()
    assert "Choose at least one" in app.warning[0].value

    # Like a browser, send everything in the form together when it is submitted.
    app.button_group(key="photo_looks").set_value(["ring"])
    app.button_group(key="photo_feelings").set_value(["itchy"])
    button(app, submit).click().run()
    assert not app.exception
    assert any("Ringworm" in text for text in texts(app))
    assert app.session_state.chat["messages"][0][1].startswith("Photo check: ")

    app.checkbox(key="breathing").check()
    button(app, submit).click().run()
    assert "112" in app.error[0].value


def test_photo_check_accepts_a_photo(app):
    from tests.test_photo import picture

    app.segmented_control(key="view").set_value("Photo check").run()
    app.file_uploader[0].set_value(("rash.jpg", picture(), "image/jpeg")).run()
    assert not app.exception and not app.error
    app.file_uploader[0].set_value(("rash.jpg", b"broken", "image/jpeg")).run()
    assert not app.exception
    assert "JPG or PNG" in app.error[0].value
