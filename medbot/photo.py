"""The photo check: suggests what a skin or eye problem could be from guided answers.

The photo itself is never interpreted. In independent tests, openly available skin
models were wrong far more often than right, especially on darker skin, and a confident
wrong answer about a mole or an infection can hurt someone. So the user describes what the
photo shows, and explicit rules compare that with the NHS and WHO descriptions.
"""

import base64
import html
import io
from dataclasses import dataclass
from datetime import datetime

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from medbot.engine import Reply
from medbot.library import HEADINGS, Condition, Library
from medbot.safety import EMERGENCY_NUMBER, EMERGENCY_TEXT

MAX_SIDE = 1400
MIN_SIDE = 200
MAX_PIXELS = 25_000_000
MAX_RESULTS = 3
MIN_SCORE = 3

EMERGENCY_SIGNS = {
    "breathing": "Trouble breathing, or swelling of the face, lips, tongue or throat",
    "bruise_rash": "A rash like small bruises that doesn't fade when you press a glass on it",
    "very_ill": "Confusion, fainting, a stiff neck, or being very drowsy or hard to wake",
    "peeling": "Skin blistering or peeling over a large area, or purple or black patches",
}
URGENT_SIGNS = {
    "spreading": "Skin that is hot, painful and swollen, or a redness that is spreading fast",
    "eye_danger": "Eye pain, changes in vision, or light hurting the eyes",
    "young": "The person is under 3 months old",
    "immune": "Diabetes, pregnancy or a weak immune system",
}
PLACES = {
    "scalp": "Scalp",
    "face": "Face",
    "mouth": "In or around the mouth",
    "eye": "Eye or eyelid",
    "trunk": "Neck, chest, back or tummy",
    "groin": "Groin, armpit or skin folds",
    "arms": "Arms or elbows",
    "hands": "Hands, wrists or between fingers",
    "legs": "Legs or knees",
    "feet": "Feet or toes",
    "all_over": "All over the body",
}
LOOKS = {
    "ring": "A ring, clearer in the middle",
    "scaly_patch": "A scaly or flaky patch",
    "silvery": "Thick, silvery-white or grey scales",
    "dry_cracked": "Dry, cracked skin",
    "pale_patch": "A pale or white patch",
    "small_bumps": "Small raised spots or bumps",
    "welts": "Raised patches that come and go",
    "blisters": "Fluid-filled blisters",
    "honey_crust": "Golden or yellow-brown crusts",
    "pimples": "Pimples, blackheads or whiteheads",
    "pus_lump": "One painful lump with pus",
    "hot_swollen": "An area that is hot, swollen and painful",
    "tracks": "Thin lines, with a dot at one end",
    "mole": "A mole or dark mark that is new, changing, uneven or bleeding",
    "red_eye": "A red, watery or sticky eye",
    "eyelid_lump": "A lump on the eyelid",
    "mouth_ulcers": "Ulcers inside the mouth",
}
FEELINGS = {
    "itchy": "Itchy",
    "itchy_night": "Itching that is much worse at night",
    "painful": "Painful",
    "burning": "Burning, tingling or prickly",
    "numb": "Numb, or less feeling than normal",
    "no_feeling_change": "Doesn't feel different",
}
CONTEXT = {
    "fever": "Fever, or feeling unwell",
    "one_side": "Only on one side of the body",
    "others_itch": "Someone at home is itching too",
    "after_contact": "Started after touching something, such as a detergent, metal or dye",
    "after_heat": "Started after heat or sweating",
    "after_bite": "Started after an insect bite or sting",
    "weeks": "Lasted for more than 2 weeks",
}
QUESTIONS = {
    "emergency": ("Is any of this happening now?", EMERGENCY_SIGNS),
    "urgent": ("Do any of these apply?", URGENT_SIGNS),
    "places": ("Where is it?", PLACES),
    "looks": ("What does it look like?", LOOKS),
    "feelings": ("How does it feel?", FEELINGS),
    "context": ("Anything else?", CONTEXT),
}
LABELS = {key: label for _, options in QUESTIONS.values() for key, label in options.items()}

URGENT_TEXT = (
    "**See a doctor today.** One of your answers means this should be examined soon, whatever "
    f"the cause. If the person gets worse, call {EMERGENCY_NUMBER}."
)
NO_MATCH_TEXT = (
    "Your answers don't clearly match any of the conditions I can compare. That doesn't mean "
    "it's nothing. Show a doctor or pharmacist, especially if it's painful, spreading, or has "
    "lasted more than 2 weeks."
)


class PhotoError(ValueError):
    """The file can't be used as a photo."""


@dataclass(frozen=True)
class Photo:
    """A re-encoded photo, without location or other hidden data, and tips for a better one."""

    jpeg: bytes
    tips: tuple[str, ...]


def prepare(data: bytes) -> Photo:
    """Check and clean an uploaded photo."""
    try:
        with Image.open(io.BytesIO(data)) as opened:
            small = min(opened.size) < MIN_SIDE
            # Decode big JPEGs at a lower resolution, so a phone photo can't exhaust the memory.
            opened.draft("RGB", (MAX_SIDE, MAX_SIDE))
            if opened.width * opened.height > MAX_PIXELS:
                raise PhotoError("That photo is too large. Try a JPG, or a smaller copy.")
            opened.thumbnail((MAX_SIDE, MAX_SIDE))
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except PhotoError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise PhotoError("That file isn't a photo I can open. Try a JPG or PNG.") from error

    tips = []
    if small:
        tips.append("The photo is very small. Move closer, or use the full-size original.")
    brightness = ImageStat.Stat(image.convert("L")).mean[0]
    if brightness < 50:
        tips.append("The photo is dark. Daylight near a window works best.")
    elif brightness > 235:
        tips.append("The photo is very bright. Try again without the flash.")

    clean = io.BytesIO()
    image.info.clear()
    image.save(clean, "JPEG", quality=88)
    return Photo(clean.getvalue(), tuple(tips))


def rank(library: Library, answers: set[str]) -> list[Condition]:
    """Return the conditions that fit the answers best, at most three."""
    scored = []
    for condition in library.conditions:
        look = condition.look
        if not look or not answers.intersection(look["needs"]):
            continue
        score = sum(points for key, points in look["scores"].items() if key in answers)
        if score >= MIN_SCORE:
            scored.append((score, condition))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    # A changing mole or a spreading infection comes first, even if something fits better.
    scored.sort(key=lambda s: (not s[1].look.get("urgent"), -s[0], s[1].name))
    return [c for score, c in scored if score >= best / 2 or c.look.get("urgent")][:MAX_RESULTS]


def assess(library: Library, answers: set[str]) -> Reply:
    """Turn the answers into advice. Danger signs always come first."""
    if answers.intersection(EMERGENCY_SIGNS):
        return Reply(EMERGENCY_TEXT, kind="emergency")

    conditions = rank(library, answers)
    see_today = answers.intersection(URGENT_SIGNS) or "hot_swollen" in answers
    parts = [URGENT_TEXT] if see_today else []
    if not conditions:
        return Reply("\n\n".join([*parts, NO_MATCH_TEXT]), kind="fallback")

    parts.append(
        "**What it could be**\n\nBased on your answers, not on the photo, the closest matches are:"
    )
    for number, condition in enumerate(conditions, 1):
        sections = [f"**{number}. {condition.name}**\n\n{condition.sections['overview']}"]
        for name in ("treatment", "doctor"):
            sections.append(f"*{HEADINGS[name]}*\n\n{condition.sections[name]}")
        parts.append("\n\n".join(sections))
    parts.append(
        "This is not a diagnosis. Many skin problems look alike, and only an examination can "
        "tell them apart. Don't use a steroid or antibiotic cream without advice."
    )
    return Reply(
        "\n\n".join(parts),
        sources=tuple((condition.source, condition.url) for condition in conditions),
        confidence=1.0,
    )


def summarize(answers: set[str]) -> str:
    """Describe the answers in one line, for the chat history."""
    chosen = [LABELS[key] for key in LABELS if key in answers]
    return "Photo check: " + ("; ".join(chosen) if chosen else "no details given")


def report(photo: Photo | None, answers: set[str], reply: Reply, when: datetime) -> str:
    """Return a page with the photo and answers to print or send to a doctor."""
    rows = "".join(
        f"<tr><th>{html.escape(question)}</th><td>"
        + (html.escape("; ".join(v for k, v in options.items() if k in answers)) or "None selected")
        + "</td></tr>"
        for question, options in QUESTIONS.values()
    )
    picture = ""
    if photo:
        encoded = base64.b64encode(photo.jpeg).decode("ascii")
        picture = f'<img alt="Photo supplied by the user" src="data:image/jpeg;base64,{encoded}">'
    matches = "".join(f"<li>{html.escape(title)}</li>" for title, _ in reply.sources)
    listed = f"<ul>{matches}</ul>" if matches else "<p>None listed.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Photo check summary</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}}
img{{max-width:100%;border-radius:8px}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;vertical-align:top;padding:.5rem;border-bottom:1px solid #ccc}}
th{{width:40%}}</style></head><body>
<h1>Photo check summary</h1><p>Created {when:%d %B %Y at %H:%M} UTC with Medical Bot.</p>
{picture}<h2>What the person reported</h2><table>{rows}</table>
<h2>Conditions the app compared this with</h2>{listed}
<p>Matched from the answers above by simple rules. The photo was not analysed, and this is not
a diagnosis.</p></body></html>
"""
