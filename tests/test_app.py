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

    next(b for b in app.button if b.label == "New conversation").click().run()
    assert not app.exception
    assert len(app.chat_message) == 0

    app.chat_input[0].set_value("hello").run()
    assert not app.exception
    assert len(app.chat_message) == 2


def test_suggestion_buttons_get_a_real_answer(app):
    labels = [b.label for b in app.button if b.label != "New conversation"]
    assert labels
    for label in labels:
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception
        assert app.session_state.history[-1][1].kind == "answer"
        next(b for b in app.button if b.label == "New conversation").click().run()


def test_emergency_is_highlighted(app):
    app.chat_input[0].set_value("I have chest pain").run()
    assert "112" in app.error[0].value


def test_user_text_is_shown_literally(app):
    app.chat_input[0].set_value("<b>hi</b> ![x](http://example.com/x.png)").run()
    assert not app.exception
    shown = app.chat_message[0].markdown[0].value
    assert "<b>" not in shown and "![" not in shown
