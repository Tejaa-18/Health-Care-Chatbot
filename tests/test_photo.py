import io
from datetime import UTC, datetime

import pytest
from PIL import Image

from medbot import photo
from medbot.library import Library


@pytest.fixture(scope="module")
def library():
    return Library.load()


def picture(size=(800, 600), color=(180, 140, 120), **options):
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, "JPEG", **options)
    return data.getvalue()


# How the NHS and WHO describe each condition. These check that the rules follow the
# sources. They say nothing about how often the suggestions are right for real people.
@pytest.mark.parametrize(
    ("name", "answers"),
    [
        ("Ringworm", {"ring", "itchy", "arms"}),
        ("Scabies", {"small_bumps", "itchy_night", "hands", "others_itch"}),
        ("Heat rash", {"small_bumps", "after_heat", "trunk"}),
        ("Shingles", {"blisters", "one_side", "painful", "trunk"}),
        ("Chickenpox", {"blisters", "fever", "all_over", "itchy"}),
        ("Hand, foot and mouth disease", {"blisters", "hands", "feet", "mouth_ulcers"}),
        ("Impetigo", {"honey_crust", "mouth"}),
        ("Cellulitis", {"hot_swollen", "legs"}),
        ("Eczema", {"dry_cracked", "itchy", "weeks"}),
        ("Psoriasis", {"silvery", "scaly_patch", "arms"}),
        ("Leprosy", {"pale_patch", "numb"}),
        ("Vitiligo", {"pale_patch", "no_feeling_change"}),
        ("Contact dermatitis", {"dry_cracked", "after_contact", "itchy"}),
        ("Hives", {"welts", "itchy"}),
        ("Insect bites and stings", {"small_bumps", "after_bite"}),
        ("Conjunctivitis", {"red_eye", "eye"}),
        ("Stye", {"eyelid_lump", "eye"}),
        ("Acne", {"pimples", "face"}),
        ("Boils", {"pus_lump"}),
        ("Melanoma and changing moles", {"mole"}),
    ],
)
def test_textbook_descriptions(library, name, answers):
    assert photo.rank(library, answers)[0].name == name


def test_serious_possibilities_are_never_crowded_out(library):
    everything = set(photo.LOOKS) | set(photo.FEELINGS) | set(photo.CONTEXT)
    names = [condition.name for condition in photo.rank(library, everything)]
    assert {"Melanoma and changing moles", "Cellulitis"} <= set(names)
    assert "Leprosy" in [condition.name for condition in photo.rank(library, {"pale_patch"})]


@pytest.mark.parametrize("sign", photo.EMERGENCY_SIGNS)
def test_emergency_signs_win(library, sign):
    reply = photo.assess(library, {sign, "pimples", "face"})
    assert reply.kind == "emergency" and "112" in reply.text and not reply.sources


@pytest.mark.parametrize("sign", photo.URGENT_SIGNS)
def test_urgent_signs_come_first(library, sign):
    assert photo.assess(library, {sign, "pimples"}).text.startswith("**See a doctor today.**")


def test_vague_answers_get_no_guess(library):
    reply = photo.assess(library, {"itchy", "arms"})
    assert reply.kind == "fallback" and "doctor" in reply.text


def test_every_rule_uses_a_real_answer(library):
    for condition in library.conditions:
        if condition.look:
            assert set(condition.look["needs"]) | set(condition.look["scores"]) <= set(photo.LABELS)


def test_photo_loses_its_location_and_is_resized():
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    exif.get_ifd(0x8825)[1] = "N"
    cleaned = photo.prepare(picture((4000, 3000), exif=exif.tobytes()))
    assert b"SecretCamera" not in cleaned.jpeg
    with Image.open(io.BytesIO(cleaned.jpeg)) as image:
        assert not image.getexif() and max(image.size) == photo.MAX_SIDE


def test_huge_photos_are_refused():
    data = io.BytesIO()
    Image.new("1", (6000, 6000)).save(data, "PNG")
    with pytest.raises(photo.PhotoError, match="too large"):
        photo.prepare(data.getvalue())


def test_tips_for_poor_photos():
    assert not photo.prepare(picture()).tips
    assert "dark" in photo.prepare(picture(color=(5, 5, 5))).tips[0]
    assert "small" in photo.prepare(picture((50, 50))).tips[0]


@pytest.mark.parametrize("data", [b"", b"not a photo", picture()[:200]])
def test_bad_files_are_reported(data):
    with pytest.raises(photo.PhotoError):
        photo.prepare(data)


def test_report_includes_the_photo_and_says_what_it_is_not(library):
    answers = {"ring", "itchy"}
    page = photo.report(
        photo.prepare(picture()), answers, photo.assess(library, answers), datetime.now(UTC)
    )
    assert "data:image/jpeg;base64," in page and "Ringworm" in page
    assert "not analysed" in page
