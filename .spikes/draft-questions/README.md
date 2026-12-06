# Spike: quality of model-drafted questions

**Question:** How many questions drafted by Gemma 4 E4B from the bundled dataset would the owner approve unchanged?

**Pass test:** 20 drafts. The owner counts how many to keep unchanged.

**Time box:** 1 hour, plus the owner's review.

**Setup:** Linux, `json_schema` output, temperature 0.4. 20 random 200-word chunks of the bundled text sources. The model writes a question, the required terms, and a short answer.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/draft-questions/run.py BASE_URL MODEL 20`

## Result

All 20 drafts are valid objects. The drafts are in [DRAFTS.md](DRAFTS.md).

Automatic check: in 15 of 20 drafts, every required term appears in the source text. In the other 5, the model wrote a description as a term, for example "Export permission status (Yes/No/etc.)".

Other things seen:

- Many questions ask for 3 or 4 facts at once. This makes scoring by required terms strict.
- Draft 12 asks about the retired Orchid v1 values. It is a good hard-distractor question.
- Draft 5 has a raw CSV row as its answer.

## Owner review

| Verdict | Drafts |
|---|---|
| Keep unchanged | 1 |
| Edit, then keep | 4 |
| Drop: repeats an existing question | 12 |
| Drop: wrong fact (#8: delays −1, −3, −9 s; the source says 1, 3, 9) | 1 |
| Drop: hedged answer and vague question (#18) | 1 |

The 5 kept questions are now in `eval_data/questions.json` (47 questions). Each verdict is in DRAFTS.md.

Status: **passed, with changes.** The drafts are mostly correct, but the model does not know which questions exist, so most drafts repeat one.

## Decision

1. Before a draft goes to review, Nimbus drops each draft whose required terms are not all in the source text.
2. The draft prompt asks for one fact for each question.
3. The draft prompt lists the existing questions for the source and asks for a different fact.
4. Required terms are exact values from the text, not field or column names.
5. The review shows the closest existing question beside each draft.
