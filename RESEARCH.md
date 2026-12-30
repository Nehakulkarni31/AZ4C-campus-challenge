# Research note (one page)

Sources: the starter brief, my own experiments (below), and Claude (AI) for background on BM25 and chunking.

## 1. Chunking: how I split the handbook

| Option                                        | Good for                            | Problem                                           |
| --------------------------------------------- | ----------------------------------- | ------------------------------------------------- |
| By numbered section                           | Whole policy together; easy to cite | Chapter introductions must be cut off             |
| Fixed size (150 words, 30 overlap)            | Simple                              | Cuts across sections; wrong labels                |
| Line pattern for "4.2 ..." (my first version) | Works without `#` marks             | Chapter introductions joined the previous section |

**I chose:** numbered sections **because:** one section is one policy with a number I can cite.

## 2. Retrieval: how I find the right section

| Option                     | Good for                                     | Problem                      |
| -------------------------- | -------------------------------------------- | ---------------------------- |
| Keyword (BM25)             | Grades, leave types, numbers; free and local | Misses pure paraphrases      |
| Vector search (embeddings) | Paraphrases                                  | Not tested; extra dependency |
| Hybrid                     | Both                                         | Not tested; more code        |

**I chose:** BM25 with light stemming and synonyms **because:** it is free and I can explain every score.
On 32 extra questions the right section was sent for 25 with my first version and 30 after stemming and synonyms.

## 3. Stopping made-up answers

- Superseded policies are never indexed, and instructions inside a question are ignored.
- The answer must cite a section that was sent, and its numbers and weekdays must be in that section.
- The quoted evidence must match the section, or one sentence there must support the answer.
- A rejected reply gets one retry with less text, then "Please ask HR".

## 4. My test set and my accuracy

32 questions in `eval/questions.json` (8 not covered). Model: llama3.2. Date: 30 December 2026.

Each question has its right section, and the right fact is read from that section of the handbook.

| Measure                               | Fixed-size chunks | Sections + BM25 (chosen) |
| ------------------------------------- | ----------------- | ------------------------ |
| Right fact                            | 13 / 24           | 22 / 24                  |
| Right section                         | 12 / 24           | 23 / 24                  |
| Not covered: said "ask HR"            | 7 / 8             | 8 / 8                    |
| Covered, but said "ask HR" by mistake | 11 / 24           | 1 / 24                   |

**Wrong answers:** the doctor's note question got 12 days (the yearly sick leave), a wrong number from the right
section; the office anchor day question was refused.

**What I learned:** strict answer checks blocked invented values but also refused correct answers, so I loosened
them. I improved the code against these questions, so expect lower accuracy on new ones.

**What I would try next:** hybrid search, and questions written by other people.
