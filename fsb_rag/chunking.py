"""Structure-aware chunking for the FSB report.

Rules (each one is measurable in the eval; see README):
1. Drop pages with no retrievable content (cover, FSB boilerplate, table of contents).
2. Read the printed page label ("20", "iii") off the first line, then strip it.
3. Split footnotes from the body (they sit at the bottom of each page) into their
   own chunks, so footnote text never interrupts a sentence of the body.
4. Track the section from the numbered headings ("2.1. Strategic direction ...")
   and map each section to its Sound Practice, so every chunk is labelled.
5. Pack sentences into chunks of at most MAX_CHARS, never crossing a page, with a
   one-sentence overlap between neighbours. Bullets (■) and paragraph ends are
   preferred break points.
6. The Annex (one-line summary of each practice) becomes one chunk per practice,
   labelled as a summary.
"""
import re
from dataclasses import dataclass

from .ingest import Page

MAX_CHARS = 1100
MIN_CHARS = 200

# Sound practice number -> (title, section number that contains it)
PRACTICES = {
    1: ("Strategic direction and oversight", "2.1"),
    2: ("Governance and accountability", "2.2"),
    3: ("Incorporation of AI risks into risk management framework and effective documentation of AI use", "2.3"),
    4: ("Organisational adaptability", "2.4"),
    5: ("Materiality and risk assessment", "3.2"),
    6: ("Selection process", "3.3"),
    7: ("Data governance", "3.4"),
    8: ("Explainability and transparency", "3.5"),
    9: ("Performance management", "3.6"),
    10: ("Human oversight", "3.7"),
    11: ("Cyber and ICT risk management", "3.8"),
    12: ("Third-party AI risk management", "3.9"),
}
SECTION_TO_PRACTICE = {sec: n for n, (_, sec) in PRACTICES.items()}

# Numbered headings, from the table of contents.
SECTIONS = {
    "1": "An overview of the use of AI in the financial system",
    "1.1": "AI adoption in the financial sector",
    "1.2": "Use cases and benefits of AI in the financial system",
    "1.3": "Risks and implementation challenges of AI adoption for financial institutions",
    "2": "Organisation-wide AI governance",
    "2.1": "Strategic direction and oversight",
    "2.2": "Governance and accountability",
    "2.3": "AI risk management framework and effective documentation",
    "2.4": "Organisational adaptability",
    "3": "AI lifecycle management",
    "3.1": "Stages of AI development and deployment",
    "3.2": "Materiality and risk assessment",
    "3.3": "Selection process",
    "3.4": "Data governance",
    "3.5": "Explainability and transparency",
    "3.6": "Performance management",
    "3.7": "Human oversight",
    "3.8": "Cyber and ICT risk management",
    "3.9": "Third-party AI risk management",
}
UNNUMBERED = {
    "Executive summary": "Executive summary",
    "Introduction": "Introduction",
    "Glossary": "Glossary",
    "References": "References",
}

HEADING_RE = re.compile(r"^(\d(?:\.\d)?)\.\s+(\S.*)$")
LABEL_RE = re.compile(r"^(?:[ivxlc]+|\d{1,3})$", re.I)
FOOTNOTE_RE = re.compile(r"^(\d{1,3})\s{2,}\S")
SENT_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z■“‘(])")


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    page: int  # physical PDF page (what the viewer's page counter shows)
    section: str = ""
    label: str = ""  # printed page number ("20", "iii")
    kind: str = "body"  # body | footnote | summary

    @property
    def embed_text(self) -> str:
        """What gets embedded/indexed: the section label gives each chunk its context."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def section_label(num: str | None, fallback: str = "") -> str:
    if not num:
        return fallback
    title = SECTIONS[num]
    p = SECTION_TO_PRACTICE.get(num)
    if p:
        return f"Sound Practice {p} ({PRACTICES[p][0]}), section {num}"
    return f"Section {num} {title}"


def _split_label(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    label = ""
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and LABEL_RE.match(lines[0].strip()):
        label = lines.pop(0).strip()
    return label, lines


def _split_footnotes(lines: list[str]) -> tuple[list[str], list[str]]:
    """Footnotes start at the first 'N  Text' line in the lower half of the page."""
    for i in range(len(lines) // 3, len(lines)):
        if FOOTNOTE_RE.match(lines[i]):
            rest = lines[i:]
            nums = [int(m.group(1)) for l in rest if (m := FOOTNOTE_RE.match(l))]
            if nums and nums == sorted(nums) and nums[0] <= 400:
                return lines[:i], rest
    return lines, []


def _units(lines: list[str]) -> list[str]:
    """Join wrapped lines into units (paragraphs / bullets)."""
    units: list[str] = []
    cur: list[str] = []

    def flush():
        if cur:
            units.append(re.sub(r"\s+", " ", " ".join(cur)).strip())
            cur.clear()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        s = line.strip()
        if s.startswith("■"):
            flush()
        if cur and cur[-1].endswith("-") and s[:1].islower():
            cur[-1] = cur[-1][:-1] + s  # re-join a hyphenated line break
        else:
            cur.append(s)
        if raw.endswith("  ") and s[-1:] in ".:;?":
            flush()
    flush()
    return [u for u in units if u]


def _pack(units: list[str]) -> list[str]:
    """Pack sentences into chunks <= MAX_CHARS with a one-sentence overlap."""
    sentences: list[str] = []
    for u in units:
        parts = SENT_SPLIT.split(u)
        sentences.extend(p.strip() for p in parts if p.strip())
    chunks: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for s in sentences:
        if cur and size + len(s) > MAX_CHARS:
            chunks.append(cur)
            cur = [cur[-1]] if len(cur[-1]) < MAX_CHARS // 3 else []
            size = sum(len(x) for x in cur)
        cur.append(s)
        size += len(s) + 1
    if cur:
        chunks.append(cur)
    out = [" ".join(c) for c in chunks]
    if len(out) > 1 and len(out[-1]) < MIN_CHARS:  # fold a tiny tail into the previous chunk
        out[-2] = out[-2] + " " + chunks[-1][-1] if len(chunks[-1]) == 1 else out[-2] + " " + out[-1]
        out.pop()
    return out


def _is_front_matter(page: Page, label: str, body: list[str]) -> bool:
    text = " ".join(body)
    if page.number <= 2:  # cover + FSB boilerplate
        return True
    if text.count("....") >= 3 or text.lstrip().startswith("Table of Contents"):
        return True
    return len(text.strip()) < 40


def chunk(pages: list[Page]) -> list[Chunk]:
    chunks: list[Chunk] = []
    section_num: str | None = None
    section_name = ""
    in_annex = False

    def add(text: str, page: Page, label: str, sec: str, kind: str = "body"):
        chunks.append(Chunk(id=len(chunks), text=text, page=page.number, section=sec, label=label, kind=kind))

    for page in pages:
        label, lines = _split_label(page.text)
        body, foot = _split_footnotes(lines)
        if _is_front_matter(page, label, body):
            continue

        # Walk lines; headings update the section and split the text around them.
        segments: list[tuple[str, list[str]]] = []  # (section label, lines)
        current: list[str] = []
        sec_label = section_label(section_num, section_name)
        for line in body:
            s = line.strip()
            m = HEADING_RE.match(s)
            num = None
            if m and m.group(1) in SECTIONS and s[len(m.group(1)) + 1 :].strip().startswith(SECTIONS[m.group(1)][:25]):
                num = m.group(1)
            elif s.startswith("Annex:") and not in_annex:
                num = None
                if current:
                    segments.append((sec_label, current))
                    current = []
                in_annex = True
                section_num, section_name = None, "Annex: summary list of the 12 sound practices"
                sec_label = section_name
                continue
            elif s in UNNUMBERED and len(s) < 30:
                if current:
                    segments.append((sec_label, current))
                    current = []
                in_annex = False
                section_num, section_name = None, UNNUMBERED[s]
                sec_label = section_name
                continue
            if num:
                if current:
                    segments.append((sec_label, current))
                    current = []
                in_annex = False
                section_num, section_name = num, ""
                sec_label = section_label(num)
                continue
            current.append(line)
        if current:
            segments.append((sec_label, current))

        for sec, seg_lines in segments:
            units = _units(seg_lines)
            if in_annex:
                joined = " ".join(units)  # one chunk per practice summary
                for u in re.split(r"(?=Sound Practice \d+ \()", joined):
                    if u.startswith("Sound Practice"):  # drops the wrapped heading fragment
                        add(u.strip(), page, label, "Annex: summary list of the 12 sound practices", "summary")
                continue
            for text in _pack(units):
                add(text, page, label, sec)

        if foot:
            text = re.sub(r"\s+", " ", " ".join(l.strip() for l in foot)).strip()
            if text:
                for part in _pack([text]):
                    add(part, page, label, f"Footnotes ({section_label(section_num, section_name) or 'report'})", "footnote")
    return chunks
