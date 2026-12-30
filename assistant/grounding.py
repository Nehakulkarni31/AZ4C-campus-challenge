"""Extra safety for small models: a fact check on the answer, and missing exceptions."""
import re

from .retrieval import normalise, tokenize

NUMBER_WORDS = {word: str(i) for i, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def facts_in(text: str) -> set[str]:
    """The numbers and weekdays in a text, with 'five' counted as '5'."""
    text = re.sub(r"section \d+\.\d+", "", normalise(text))
    words = re.findall(r"[a-z]+", text)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    numbers |= {NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS and w != "one"}
    return numbers | {w.removesuffix("s") for w in words if w.removesuffix("s") in WEEKDAYS}


def unsupported_facts(answer: str, section_text: str, question: str) -> set[str]:
    """Numbers or weekdays in the answer that are neither in the cited section nor in the question."""
    known = facts_in(section_text) | facts_in(question)
    new = facts_in(answer) - known
    # A calculated number is allowed when the answer shows its working with at least two known numbers.
    shows_working = bool(re.search(r"[x×*+=%]\s*\d|\d\s*[x×*+=%]", answer)) and len(facts_in(answer) & known) >= 2
    return set() if shows_working else new


def sentence_supports(question: str, answer: str, section_text: str) -> bool:
    """For a badly copied quote: is there one sentence with the answer's numbers that matches the question?"""
    facts, asked = facts_in(answer), set(tokenize(question))
    return bool(facts) and any(
        facts <= facts_in(sentence) and len(asked & set(tokenize(sentence))) > len(asked) / 2
        for sentence in re.split(r"(?<=\.)\s+|\n", section_text))


def missing_exception(answer: str, evidence: str, section_text: str) -> str:
    """If the quoted rule's paragraph has 'The exception is ...' and the answer left it out, return it."""
    quote = set(tokenize(evidence))
    for paragraph in section_text.split("\n\n"):
        found = re.search(r"The exception is[^.]*\.", paragraph)
        if not found or not quote or len(quote & set(tokenize(paragraph))) < 0.8 * len(quote):
            continue
        # Only words that are new in the exception count. "earned leave" appears in the rule too.
        rule = paragraph.replace(found.group(0), "")
        new_words = set(tokenize(found.group(0))) - set(tokenize(rule)) - {"exception"}
        if len(new_words & set(tokenize(answer))) < len(new_words) / 2:  # mentions under half of them
            return found.group(0)
    return ""


def only_matching_row(question: str, text: str) -> str:
    """If exactly one table row matches the question (e.g. "manager"), drop the other rows.

    Small models often read the value from the wrong row. With one row there is nothing to mix up.
    If no row or several rows match equally well, the table is left as it is.
    """
    lines = text.splitlines()
    rows = [i for i, line in enumerate(lines) if line.startswith("|")][2:]  # skip header and |---|
    asked = set(tokenize(question))
    scores = {i: len(asked & set(tokenize(" ".join(lines[i].split("|")[1:3])))) for i in rows}
    best = [i for i in rows if scores[i] and scores[i] == max(scores.values())]
    if len(best) != 1:
        return text
    return "\n".join(line for i, line in enumerate(lines) if i not in rows or i == best[0])


def wrong_period(question: str, quote: str) -> bool:
    """The question asks per year (or month, or week) but the quoted sentence gives a different period."""
    def periods(text: str) -> set[str]:
        return set(re.findall(r"\b(year|month|week)(?:ly)?\b", text.lower()))
    asked, said = periods(question), periods(quote)
    return bool(asked and said and not asked & said)
