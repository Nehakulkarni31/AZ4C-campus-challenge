# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part                                                                                                                | Points |
| ------------------------------------------------------------------------------------------------------------------- | ------ |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50     |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set                          | 15     |
| Video                                                                                                               | 15     |
| Code quality                                                                                                        | 10     |
| Your own tests                                                                                                      | 5      |
| README notes and an honest AI-use note                                                                              | 5      |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### Run it on a fresh laptop (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python data/generate.py --me your.email@example.com
# Model, option 1 (free, local): ollama pull llama3.2   (the default, nothing else to set)
# Model, option 2 (Groq): export GROQ_API_KEY="your-key"   # PowerShell: $env:GROQ_API_KEY="your-key"
python ask.py "How many casual leaves do I get?"
python -m pytest                   # sample and live tests need the model to be running
python eval/run_eval.py --approach B --pause 0   # my own 32 questions
```

Any OpenAI-compatible model works: set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. These take priority over
`GROQ_API_KEY`. You can also put these lines in a `.env` file (never commit it); terminal variables win over it.

### How it works

1. `chunking.py`: one chunk per numbered section. Superseded policies (Appendix A) are never indexed.
2. `retrieval.py`: BM25 keyword search picks the top sections (plus extra ones for two-part questions).
3. `qa.py`: the model answers from those sections only and must quote its evidence.
   If the section or the evidence does not check out, the answer is "Please ask HR".
4. `grounding.py`: when one table row matches the question only that row is sent; numbers and weekdays in the answer must be in the cited section, and a skipped exception is
   added back. A rejected reply gets one more try with the top 3 sections. Set `HR_DEBUG=1` to see why.

I changed one line in `llm.py`: it now sends a `User-Agent` header, because Groq is reported to reject Python's default one.

### Results

On my own 32 questions and my own handbook: 22/24 right fact, 23/24 right section, 8/8 "ask HR". All 39 tests pass.
I improved the code against these questions, so expect less on new ones. Details are in `RESEARCH.md`.

### What was hard

- My first version let a chapter introduction spill into the previous section, so answers cited the wrong one.
- Extra code that "corrected" the model's section by word overlap sometimes broke a correct citation.
- The local model read the wrong table row and the wrong sentence, and once gave a weekday that was not in the
  section it cited. A quote check alone did not catch these.
- My first answer checks were too strict and refused correct answers.
- Superseded policies look almost the same as current ones, so they are removed before search.
- Employees use different words from the handbook ("WFH", "vacation"), so search words are expanded.
- The free tier has low rate limits, so the code waits and retries on HTTP 429.

### What I would improve

- Try hybrid search (BM25 + local embeddings) for questions that share no words with the handbook.
- Check the meaning of the answer. Today it checks the quote, numbers and weekdays, not other wording.
- Test on questions written by other people: I tuned and tested on the same small set.

### How I used AI tools

I used Claude (Anthropic) heavily. I had my own first version; Claude reviewed it and rewrote much of the code,
tests, evaluation script and documents. I ran the evaluation and tests on my laptop with a local model, reported
the failures back, and we fixed them over several rounds.
