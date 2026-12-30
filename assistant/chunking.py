"""Splits the handbook into one chunk per numbered section."""
import re
from dataclasses import dataclass

CHAPTER_HEADING = re.compile(r"^## +(.*)")
SECTION_HEADING = re.compile(r"^### +([A-Z]\.\d+|\d+\.\d+) +(.*)")


@dataclass
class Section:
    number: str   # "4.2"
    title: str    # "Earned leave"
    chapter: str  # "4. Kinds of leave"
    text: str = ""

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}"


def split_into_sections(handbook: str) -> list[Section]:
    """Return every current section. Superseded chapters are left out, so they can never be an answer."""
    sections, chapter, current = [], "", None
    for line in handbook.splitlines():
        chapter_match = CHAPTER_HEADING.match(line)
        section_match = SECTION_HEADING.match(line)
        if chapter_match:
            chapter, current = chapter_match.group(1).strip(), None
        elif section_match and "superseded policies" not in chapter.lower():
            current = Section(section_match.group(1), section_match.group(2).strip(), chapter)
            sections.append(current)
        elif current:
            current.text += line + "\n"
    return sections
