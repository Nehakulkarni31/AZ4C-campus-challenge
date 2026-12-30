"""Compares Approach A (fixed-size chunks + word overlap) with Approach B (sections + BM25).

python eval/run_eval.py --retrieval-only   # free: no model calls
python eval/run_eval.py                    # both approaches with the model (about 64 calls)
python eval/run_eval.py --approach B
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant.chunking import Section                       # noqa: E402
from assistant.qa import ask_model, build_index              # noqa: E402
from assistant.retrieval import normalise, search, tokenize  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.json")


def plain(text: str) -> str:
    return " ".join(normalise(text).replace("₹", "").split())


def fixed_chunks(handbook: str, size: int = 150, overlap: int = 30) -> list[Section]:
    """Approach A: cut every `size` words. Each chunk is labelled with the section that fills most of it."""
    words, owners, current = [], [], "0.0"
    for line in handbook.splitlines():
        heading = re.match(r"### +([A-Z]\.\d+|\d+\.\d+)", line)
        current = heading.group(1) if heading else current
        words += line.split()
        owners += [current] * len(line.split())
    chunks = []
    for start in range(0, len(words), size - overlap):
        number = Counter(owners[start:start + size]).most_common(1)[0][0]
        chunks.append(Section(number, "", "", " ".join(words[start:start + size])))
    return chunks


def simple_search(chunks: list[Section], question: str) -> list[Section]:
    words = set(tokenize(question))
    return sorted(chunks, key=lambda c: len(words & set(tokenize(c.text))), reverse=True)[:5]


def expected_facts(item: dict, sections: list[Section]) -> list[str]:
    """Read the right answer out of YOUR handbook, so the test works with any numbers."""
    text = plain(" ".join(s.text for s in sections if s.number == item["section"]))
    match = re.search(item["pattern"], text)
    if not match:
        sys.exit(f"Pattern not found in section {item['section']}: fix it in questions.json ({item['question']})")
    return list(match.groups())


def show(name: str, right: int, total: int) -> None:
    print(f"  {name:38} {right}/{total} ({100 * right / total:.0f}%)")


def score_retrieval(items: list[dict], retrieve, sections: list[Section]) -> None:
    covered = [i for i in items if i["section"]]
    top1 = top5 = fact = 0
    for item in covered:
        found = retrieve(item["question"])
        numbers = [s.number for s in found]
        top1 += numbers[:1] == [item["section"]]
        top5 += item["section"] in numbers
        text = plain(" ".join(s.text for s in found))
        fact += all(f in text for f in expected_facts(item, sections))
    show("Right section ranked first", top1, len(covered))
    show("Right section sent to model", top5, len(covered))
    show("Right fact sent to model", fact, len(covered))


def score_answers(items: list[dict], retrieve, sections: list[Section], pause: float) -> None:
    facts = numbers = abstained = false_refusals = 0
    for item in items:
        got = ask_model(item["question"], retrieve(item["question"]))  # errors stop the run, on purpose
        if item["section"] is None:
            correct = got["section"] is None
            abstained += correct
        else:
            fact_ok = all(re.search(rf"\b{re.escape(f)}\b", plain(got["answer"]))
                          for f in expected_facts(item, sections))
            section_ok = str(got["section"]).split(" ")[0] == item["section"]
            facts, numbers = facts + fact_ok, numbers + section_ok
            false_refusals += got["section"] is None
            correct = fact_ok and section_ok
        if not correct:
            print(f"  WRONG: {item['question']} -> {got}")
        time.sleep(pause)
    covered = sum(1 for i in items if i["section"])
    show("Fact accuracy", facts, covered)
    show("Section accuracy", numbers, covered)
    show("'Please ask HR' when not covered", abstained, len(items) - covered)
    show("Refused a covered question (lower=better)", false_refusals, covered)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--approach", choices=["A", "B"])
    parser.add_argument("--pause", type=float, default=12, help="seconds between calls (free-tier limits)")
    args = parser.parse_args()

    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    handbook, index = build_index()
    chunks = fixed_chunks(handbook)
    retrievers = {"A": lambda q: simple_search(chunks, q), "B": lambda q: search(index, q, handbook)}
    for name in [args.approach] if args.approach else ["A", "B"]:
        print(f"\nApproach {name} ({len(items)} questions)")
        if args.retrieval_only:
            score_retrieval(items, retrievers[name], index.sections)
        else:
            score_answers(items, retrievers[name], index.sections, args.pause)


if __name__ == "__main__":
    main()
