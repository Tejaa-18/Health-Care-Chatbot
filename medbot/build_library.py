"""Build data/library.json.gz from MedQuAD.

    git clone --depth 1 https://github.com/abachaa/MedQuAD
    python -m medbot.build_library MedQuAD

MedQuAD (Ben Abacha and Demner-Fushman, 2019, CC BY 4.0) collects health answers
published by the US National Institutes of Health and the CDC.
"""

import argparse
import gzip
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote_plus

from medbot.paths import LIBRARY_PATH

# Folder prefix: (name shown to users, preference when several sources cover a condition).
# Plain-language sources come first. NIHSeniorHealth (7) has closed, and folders 10 to 12
# have no answers.
SOURCES = {
    "4": ("MedlinePlus", 0),
    "9": ("CDC", 1),
    "5": ("NIH: Diabetes, digestive and kidney diseases (NIDDK)", 2),
    "8": ("NIH: Heart, lung and blood (NHLBI)", 3),
    "6": ("NIH: Neurological disorders (NINDS)", 4),
    "1": ("NIH: National Cancer Institute", 5),
    "3": ("MedlinePlus Genetics", 6),
    "2": ("NIH: Rare diseases (GARD)", 7),
}
SECTIONS = {
    "information": "overview",
    "symptoms": "symptoms",
    "treatment": "treatment",
    "causes": "causes",
    "genetic changes": "causes",
    "prevention": "prevention",
    "exams and tests": "diagnosis",
    "outlook": "outlook",
    "complications": "complications",
    "inheritance": "inheritance",
    "susceptibility": "risk",
    "frequency": "frequency",
}
# MedlinePlus also covers wellness, safety and policy. Keep these despite their category.
KEEP_OTHER = {
    "Blood Clots", "Cholesterol", "Ebola", "HPV", "Lice", "MRSA", "Triglycerides", "Vitamin D",
    "Tonsils and Adenoids", "Sexual Problems in Men", "Sexual Problems in Women",
}  # fmt: skip
# Pages that aren't about a health condition, whatever their category says. Suicide and
# self-harm are left to the crisis rules.
SKIP = {
    "Bullying", "Creatinine", "Dentures", "Disabilities", "Divorce", "Earthquakes", "Falls",
    "Floods", "Memory", "Pain", "Parenting", "Self-harm", "Suicide",
}  # fmt: skip
SKIP_TITLES = re.compile(
    r"Prevent diabetes problems|Diabetes Care Records|^4 Steps|^Am I|^I Can|Financial Help"
    r"|Resource List|Program \(NHPP\)|Preparing for|^Monitor|Living with|My Child|Professionals\)"
    r"|^Overview|^Nutrition for|Eat Right|^Smoking and|^Causes of|^Treatment Methods|^Diagnosis of"
)
MAX_SECTION = 1400


def clean_title(title: str) -> str:
    title = " ".join(title.split())
    title = re.sub(r"^(?:What I need to know about|Your Guide to|Parasites -) ", "", title)
    return re.sub(
        r" in Adults$| and How Its Treated$|: Hepatitis A through E.*$", "", title, flags=re.I
    )


def _drop_pronunciation(match: re.Match[str]) -> str:
    """Remove guides such as "(POL-e-si-THEE-me-ah)", but keep other brackets."""
    text = match.group()
    is_guide = text.count("-") >= 2 and re.search(r"-[A-Z]{2,}|[A-Z]{2,}-", text)
    return "" if is_guide and not re.search(r"\d", text) else text


def clean(text: str) -> str:
    """Turn a scraped answer into short paragraphs and bullet lists."""
    text = re.sub(r"\s?\([^()]{5,80}\)", _drop_pronunciation, text)
    text = re.sub(r"(?<=[a-z]{2}[.,])\d{1,2}(?=\s|$)", "", text)  # Footnote numbers.
    text = re.sub(
        r"\b(do|does|did|is|are|was|were|has|have|should|could|would)nt\b", r"\1n't", text
    )
    # The app never gives doses, so the library mustn't either.
    text = re.sub(r"[^.\n]*\b\d+ ?mg(?:/kg| taken)[^.\n]*\.", "", text)
    # GARD appends long, machine-made symptom tables that are unreadable as text.
    text = re.split(r"(?:The )?Human Phenotype Ontology", text)[0]
    text = re.sub(r"^(?:What|How|Is|Are|Who|Can)\b[^?]{0,200}\?\s*", "", text.strip())
    parts = []
    for part in re.split(r"\s*\n\s*|\s{3,}", text):
        part = re.sub(r"\s+", " ", part).strip()
        if not part or part == "-":
            continue
        if part.startswith("- ") or part.count(" - ") > 1:  # Lists that lost their line breaks.
            first, *rest = part.split(" - ")
            parts.extend([first, *(f"- {item}" for item in rest)])
            continue
        if re.fullmatch(r"(?:NIH: .*|Centers for Disease Control and Prevention.*)", part):
            continue
        parts.append(part)

    lines, size = [], 0
    for part in parts:
        if size and size + len(part) > MAX_SECTION:
            break
        bullet = part.startswith("- ")
        if lines and not (bullet and lines[-1].startswith("- ")):
            lines.append("")
        lines.append(part)
        size += len(part)
    if lines and len(lines[-1]) > MAX_SECTION:
        lines[-1] = lines[-1][:MAX_SECTION].rsplit(". ", 1)[0] + "."
    # A heading or "Symptoms include" with nothing after it makes no sense.
    while lines and (not lines[-1] or not re.search(r"[.!?)]$", lines[-1])):
        if lines[-1].startswith("- "):
            break
        lines.pop()
    return "\n".join(lines).strip()


def link(folder: str, url: str, name: str) -> str:
    """Return a link that works today. Many of the 2019 addresses don't."""
    if folder == "4":
        return "https://medlineplus.gov/" + url.rsplit("/", 1)[-1]
    if folder == "3":
        return f"https://medlineplus.gov/genetics/condition/{url.rstrip('/').rsplit('/', 1)[-1]}/"
    if folder in "189" and "/nczved/" not in url:  # That part of the CDC site has gone.
        return url.replace("http://", "https://")
    return (
        "https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta"
        f"?v%3Aproject=medlineplus&query={quote_plus(name)}"
    )


def read_document(path: Path, folder: str) -> dict | None:
    root = ET.parse(path).getroot()
    name = clean_title(root.findtext("Focus") or "")
    if name in SKIP or SKIP_TITLES.search(name):
        return None
    if folder == "4" and root.findtext(".//Category") != "Disease" and name not in KEEP_OTHER:
        return None
    sections: dict[str, str] = {}
    for pair in root.iter("QAPair"):
        section = SECTIONS.get(pair.find("Question").get("qtype"))
        answer = clean(pair.findtext("Answer") or "")
        if section and section not in sections and len(answer) > 40:
            sections[section] = answer
    if not name or not sections:
        return None
    synonyms = [" ".join(s.text.split()) for s in root.iter("Synonym") if s.text]
    label, rank = SOURCES[folder]
    return {
        "name": name,
        "synonyms": synonyms,
        "source": label,
        "rank": rank,
        "url": link(folder, root.get("url", ""), name),
        "sections": sections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the condition library from MedQuAD.")
    parser.add_argument("medquad", type=Path, help="a checkout of github.com/abachaa/MedQuAD")
    args = parser.parse_args()

    documents = []
    for folder in sorted(args.medquad.glob("[0-9]_*")):
        prefix = folder.name.split("_")[0]
        if prefix in SOURCES:
            found = (read_document(path, prefix) for path in sorted(folder.glob("*.xml")))
            documents.extend(document for document in found if document)
    if not documents:
        parser.error(f"no MedQuAD documents in {args.medquad}")

    documents.sort(key=lambda d: (d["rank"], d["name"]))
    data = json.dumps(documents, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    LIBRARY_PATH.write_bytes(gzip.compress(data, 9, mtime=0))
    names = {document["name"].lower() for document in documents}
    print(f"Saved {len(documents)} documents on {len(names)} conditions to {LIBRARY_PATH}")


if __name__ == "__main__":
    main()
