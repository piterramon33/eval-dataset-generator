# Roadmap

Planned improvements, in the order they are meant to be built. Each one comes from a problem
seen while running the tool, not from a wish list. Each entry says what to change, where, and
how to know it is done, so it can be picked up without the history behind it.

Done so far:

- The judge reads the application context (see "How a run is judged" in the README).
- Failed cases can be retried in place (`evalgen retry`).
- Each run stores a SHA-256 of its system prompt and the tokens it was billed. `retry` refuses a
  different system prompt, and adds its own tokens to the run's totals. Tokens are model and
  judge together; splitting them by role, or showing dollars from a price list kept current,
  are possible follow-ups if a cost per role turns out to matter.
- `evalgen compare --min-significance 0.05` gates on a paired exact McNemar test, so a
  single noisy case on a small set no longer blocks a release; the report always shows the
  flips and the p-value, and on small sets how much one case moves the pass rate.

## 1. Score runs with the Message Batches API

**Why.** Two of the scoring runs lost a third to a half of their cases to dropped connections.
The Message Batches API is processed server side and polled for results, so a dropped
connection does not lose work, and it costs about half as much. Check the current docs for
the exact discount, limits and how long a batch can take before relying on these.

**What to change.**

- `llm.py`: a batch path for the two calls per case. Generation and judging depend on each other
  (the judge needs the output), so it is two batches: first all generations, then all judge
  calls on the outputs that came back.
- `score.py`: a `score_model_batch` (or a `--batch` flag on `score`) that submits, polls with
  backoff, maps results back by `custom_id` (use the case id), and stores the run exactly as
  `score_model` does, so `compare`, `retry` and the app work unchanged. A case that failed in the
  batch is stored with its error, and `evalgen retry` (non-batch) still finishes it.
- Because a batch can take a long time, record the batch ids on the run so a process that stops
  can pick the batch up again instead of paying for it twice.

**Done when.** A batch run of the stub set produces the same results table as a normal run, with
the batch API mocked in tests, and a stopped run can be resumed from its batch ids.

## Smaller ideas, not scheduled

- Per-case grading criteria. Most cases share the same two generic criteria, which give the judge
  little to check. The drafting prompt could be pushed harder for case-specific criteria, and the
  review screen could flag cases that only have the generic pair.
- Cluster with embeddings instead of TF-IDF, which groups paraphrases poorly (see `cluster.py`).
- An example GitHub Actions workflow that runs `evalgen compare` and blocks a release on exit 1.
