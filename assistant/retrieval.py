"""Finds the sections most likely to answer a question, using BM25 keyword search (no API, no downloads)."""
import math
import re
import unicodedata
from collections import Counter

from .chunking import Section

STOP_WORDS = set("""a an the is are am be was do does did can could will would should may i me my we our you your
it its of in on at to for from by with and or if how what when where which who much many get gets have has
there this that any per company policy please tell about""".split())

# Everyday words employees use -> words the handbook is likely to use.
SYNONYMS = {
    "wfh": "work from home", "remote": "work home remotely", "quit": "resign notice",
    "resign": "notice", "vacation": "earned leave", "holiday": "holiday leave",
    "reimburse": "claim expense", "stolen": "lost stolen", "wedding": "marriage",
    "father": "paternity parent", "grandmother": "grandparent", "grandfather": "grandparent",
    "died": "death bereavement", "passed": "death bereavement",
    "saturday": "weekly off weekend", "sunday": "weekly off weekend", "mother": "maternity parent", "pf": "provident fund",
}
ABBREVIATION_LINE = re.compile(r"^- +([A-Z&]{2,}): +([^(.]+)", re.MULTILINE)


def normalise(text: str) -> str:
    """Lower case, plain spaces and hyphens, and '3,00,000' -> '300000'."""
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2010", "-").replace("\u2011", "-")
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def stem(word: str) -> str:
    """Very small stemmer, so that 'approve', 'approved' and 'approval' all match."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for ending in ("ing", "ed", "al"):
        if len(word) > len(ending) + 2 and word.endswith(ending):
            word = word[:-len(ending)]
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9&]+", normalise(text)) if w not in STOP_WORDS]


def expand(question: str, handbook: str) -> str:
    """Add synonyms and the handbook's own abbreviations (CL, EL, ...) to the search words."""
    meanings = dict(SYNONYMS)
    meanings.update({short.lower(): full for short, full in ABBREVIATION_LINE.findall(handbook)})
    words = re.findall(r"[a-z&]+", question.lower())
    extra = [meanings[w] for w in words if w in meanings]
    return " ".join([question, *extra])


class BM25:
    """Scores sections: rare words count more, and long sections get no unfair advantage."""

    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        self.sections, self.k1, self.b = sections, k1, b
        # The title is repeated because a match in the title is a strong signal.
        self.docs = [Counter(tokenize(f"{s.title} {s.title} {s.title} {s.chapter} {s.text}")) for s in sections]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.doc_frequency = Counter(word for doc in self.docs for word in doc)

    def _score(self, words: list[str], index: int) -> float:
        doc, total, score = self.docs[index], len(self.docs), 0.0
        length_penalty = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length)
        for word in set(words):
            if word in doc:
                found_in = self.doc_frequency[word]
                rarity = math.log(1 + (total - found_in + 0.5) / (found_in + 0.5))
                score += rarity * doc[word] * (self.k1 + 1) / (doc[word] + length_penalty)
        return score

    def top(self, text: str, count: int) -> list[Section]:
        words = tokenize(text)
        scored = [(self._score(words, i), i) for i in range(len(self.sections))]
        best = sorted((pair for pair in scored if pair[0] > 0), reverse=True)[:count]
        return [self.sections[i] for _, i in best]


def search(index: BM25, question: str, handbook: str) -> list[Section]:
    """Top 5 for the whole question, plus top 2 for each half of a two-part question."""
    found = index.top(expand(question, handbook), 5)
    parts = [p for p in re.split(r"\?|\band\b|\balso\b", question) if len(tokenize(p)) >= 2]
    if len(parts) > 1:
        for part in parts:
            found += [s for s in index.top(expand(part, handbook), 2) if s not in found]
    return found
