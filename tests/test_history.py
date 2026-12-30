import json

from medbot import Reply, history


def chat(text="hello", updated="2026-01-01T00:00:00+00:00"):
    result = history.new_chat()
    reply = Reply("Hi", "emergency", sources=(("NHS", "https://www.nhs.uk/"),), details="More")
    return {**result, "updated": updated, "messages": [("user", text), ("assistant", reply)]}


def test_round_trip():
    original = chat("மருத்துவர் <b>")
    assert history.load([history.dump(original)]) == [original]


def test_newest_first_and_limited():
    chats = [
        chat(updated=f"2026-01-01T{h:02}:{m:02}:00+00:00") for h in range(3) for m in range(30)
    ]
    loaded = history.load([history.dump(item) for item in chats])
    assert len(loaded) == history.MAX_CHATS
    assert loaded[0]["updated"] == "2026-01-01T02:29:00+00:00"


def test_damaged_chats_are_skipped():
    good = history.dump(chat())
    script = json.loads(good)
    script["messages"][1]["sources"] = [["x", "javascript:alert(1)"]]
    bad = ["", "null", "[]", "{}", good.replace('"user"', '"system"'), json.dumps(script), None, 5]
    assert len(history.load([*bad, good])) == 1
    assert history.load("nonsense") == []


def test_title():
    assert history.title(history.new_chat()) == "New chat"
    assert len(history.title(chat("word " * 50))) <= history.TITLE_LENGTH
