import pytest

from medbot import ChatEngine


@pytest.fixture(scope="session")
def engine() -> ChatEngine:
    """The committed model, as it ships."""
    return ChatEngine.load()
