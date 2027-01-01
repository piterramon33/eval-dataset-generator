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
- `evalgen score --batch` scores a run through two message batches at half the price;
  the batch ids are stored as they are created, so `evalgen resume-batch` picks up a
  stopped run instead of paying twice. Verified with a real 18-case run on 2026-12-26: same pass rate and mean score as the direct baseline.
- `evalgen import-evalset` loads an exported eval set into a fresh database, and
  `examples/github-actions/regression-gate.yml` uses it to score the base and the pull
  request version in one job and block on a regression. Tested offline with the stub LLM;
  the workflow itself has not run on GitHub with the real API.
- Every case has its own grading criteria. The sample cases were drafted by the offline stub,
  which always writes the same two generic criteria, so on 2026-12-28 they were rewritten by
  hand. A test on 2026-12-31 drafted 5 cases from the sample logs with `claude-opus-5-5`: all
  had 4 or 5 case-specific, checkable criteria and flagged the facts a reviewer should confirm,
  so the drafting prompt needed no change.

## Next: smaller ideas, not scheduled

- Cluster with embeddings instead of TF-IDF, which groups paraphrases poorly (see `cluster.py`).
