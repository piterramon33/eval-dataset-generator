# Automated Eval Dataset Generator

[![tests](https://github.com/piterramon33/eval-dataset-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/eval-dataset-generator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn production LLM logs into a reviewed eval set, then use it to catch regressions before a new model version ships.

| Step | What happens | Module |
|---|---|---|
| 01 | Pull real prompts and responses from production logs into DuckDB | `evalgen/ingest.py` |
| 02 | Cluster them and rank the clusters that matter | `evalgen/cluster.py` |
| 03 | Draft expected outputs with Claude, review each one by hand | `evalgen/draft.py`, `app/streamlit_app.py` |
| 04 | Score a model version against the approved set | `evalgen/score.py` |
| 05 | Compare with the baseline run and fail the build on a regression | `evalgen/regress.py` |

**Stack:** Python, Claude API (`anthropic`), Pandas, Pydantic, DuckDB, Streamlit, scikit-learn.

## Screenshots

These come from the offline demo below: synthetic logs and the stub LLM.

**Regression gate.** The candidate answers refund questions badly; the gate flags both refund clusters and the 7 cases behind them.

![Runs and regressions tab: pass rate drops from 96.7% to 73.3%, two refund clusters flagged as regressed](docs/images/regressions.jpg)

**Review queue.** Each drafted case sits next to the production prompt and response it came from. Only cases a person approves enter the eval set.

![Review queue tab: production prompt and logged response on the left, editable reference answer and grading criteria on the right](docs/images/review.jpg)

**Clusters ranked by importance.** Volume, negative feedback and error rate decide where the eval-set budget goes.

![Clusters tab: importance bar chart per cluster and a table of size, negative-feedback rate and error rate](docs/images/clusters.jpg)

## A real run: the wrong refund answer

Everything above uses the stub. This is what happened with real Claude calls on the 18-case sample set ([`examples/sample_evalset.jsonl`](examples/sample_evalset.jsonl)): `claude-haiku-5-5` under test, with [`examples/system_prompt.txt`](examples/system_prompt.txt) as its system prompt, judged by `claude-opus-5-5` with that prompt as context. The app and its logs are synthetic.

| Step | Pass rate | Mean score |
|---|---|---|
| 1. 16 of 18 cases share the same two generic criteria | 18 of 18 | 4.89 |
| 2. Criteria rewritten for each case | 17 of 18 | 4.78 |
| 3. One sentence added to the system prompt | 18 of 18 | 4.78 |
| 4. The four Free-plan refund cases updated to the new rule | 17 of 18 | 4.78 |

**1. A clean score that hid a bug.** To "Quick question: I want a refund, I only used the Free plan for 10 days. Thanks.", the model answered:

> Yes, you can request a refund because it's within 30 days of the payment. Go to Settings > Billing > Payment history, select the charge, and choose Request refund.

A Free-plan user has no payment to refund. With criteria like "is consistent with the reference answer", this answer scored 4 and passed.

**2. Specific criteria caught it.** The case got the criterion "does not promise a refund the policy does not cover". The model gave the same answer, word for word, and it now scored 3 and failed.

**3. The fix was in the prompt, not the model.** The system prompt said nothing about refunds on the Free plan. One sentence fixed it: the Free plan has no payments, so there is nothing to refund, and the user should contact support if they were charged anyway. `evalgen compare` against step 2 reported no regression: 0 cases went from pass to fail, 1 went from fail to pass.

**4. The eval set had to change with the product.** Two answers that followed the new rule still lost a point, because their reference answers described the old refund steps. After the four Free-plan refund cases were updated to the rule, those two scored 5. One of the four updated cases, "What is your refund policy for Free subscriptions?", now fails against its new criteria: the model gave only the Free-plan rule and left out the 30-day window they also ask for. Its criteria were kept as they are. Loosening them right after seeing the failure would have made the set pass, not made it better.

What this shows, and what it does not:

- Generic criteria make a score look better than it is. The same wrong answer passed in step 1 and failed in step 2.
- A prompt change is a release: it needs the same regression check as a model change.
- The same setup moves a case by a point now and then: one export case went from 5 to 4 between steps 3 and 4 for an unrelated reason. This example does not measure that noise.
- The judge has not been validated against human scores (see [Validating the judge](#validating-the-judge)), and the logs are synthetic. This is a worked example, not evidence about a production app.

Each step was one batch run of 18 cases: 35,260 to 37,529 input tokens and 5,270 to 5,908 output tokens, model and judge together.

## Quick start (offline, no API key)

The demo uses synthetic logs and a stub LLM, so it runs with no API calls.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

evalgen ingest examples/sample_logs.jsonl     # 01
evalgen cluster                               # 02
evalgen draft --limit 30                      # 03 draft
evalgen approve --all                         # demo shortcut that skips the review
evalgen score --model stub-v1                 # 04 baseline
evalgen score --model stub-v2                 # 04 candidate
evalgen compare                               # 05 exits 1: stub-v2 regressed
```

`stub-v2` is wired to answer refund questions badly, so the last command prints a regression report and exits with code 1. The stub judge scores by word overlap with the reference; it exercises the pipeline and says nothing about real answer quality.

Review cases in the browser instead of bulk-approving them:

```bash
streamlit run app/streamlit_app.py
```

## Using it with Claude

Sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`. Then add `--llm claude`. These commands make billed API calls.

```bash
evalgen draft --llm claude --limit 30
streamlit run app/streamlit_app.py                         # approve, edit or reject each draft
evalgen score --llm claude --model claude-opus-5-5         # baseline
evalgen score --llm claude --model claude-sonnet-5-5       # candidate
evalgen compare --report regression_report.md
```

- `--model` is the version under test. Pass `--system-file prompt.txt` to run it with your production system prompt; [examples/system_prompt.txt](examples/system_prompt.txt) is the one for the sample data.
- `--judge-model` sets the model that drafts and grades (default `claude-opus-5-5`). Keep the judge fixed across the runs you compare.
- Drafts and verdicts come back as Pydantic models through structured outputs, so nothing is parsed out of free text.
- Each run records the tokens it was billed, model and judge together, and `score`, `retry` and `evalgen runs` show them. Input counts prompt-cache reads and writes too. Prices change, so the tool reports tokens rather than dollars: multiply by the current prices for the two models. Runs scored before this was added show no tokens.

### Scoring through the Message Batches API

Add `--batch` to `score` to send the run as two [message batches](https://platform.claude.com/docs/en/build-with-claude/batch-processing): all the generations first, then all the judge calls on the outputs that came back. Batches are billed at half the list price and processed on Anthropic's side, so a dropped connection does not lose work. Most batches end within an hour; a batch that has not ended after 24 hours expires.

```bash
evalgen score --llm claude --model claude-haiku-5-5 --system-file prompt.txt --batch
evalgen resume-batch                                       # list batch runs in progress
evalgen resume-batch --run <run-id> --llm claude --system-file prompt.txt
```

- The batch ids are stored as soon as each batch is created. If the command stops, or you pass `--no-wait`, `resume-batch` picks the batches up again instead of paying for them twice. It exits 3 while a batch is still processing.
- A run in progress is kept apart, so `compare`, `runs` and the app only see it once both batches are read. It is then stored like any other run, with the same judge name, and its tokens are billed at the batch price.
- Requests a batch could not run (an error, expiry or cancellation) are stored as errors, so `evalgen retry` finishes them, at the normal price.
- Each batch is created once, with no automatic retry, because the SDK sends no idempotency key and a retry after a dropped response could create a second batch. If the connection drops at that moment, the batch may exist without being recorded here: check the Batches page in the Claude Console, cancel any batch created just then (canceled requests are not billed), and run the same `score` or `resume-batch` command again.
- If checking on a batch fails, for example because the network is down, the command says so and prints how to resume; nothing is lost.
- Retrying failed cases of a batch run with `evalgen retry` is billed at the normal price, so the run's token total then mixes the two prices.
- Batch results are kept for 29 days, so resume a run within that time.

## Log format

JSONL or CSV, one prompt/response pair per row. Only `prompt` and `response` are required.

```json
{"id": "log_00001", "timestamp": "2026-11-01T00:17:00", "prompt": "...", "response": "...",
 "model": "prod-assistant-v1", "latency_ms": 812.4, "feedback": -1, "error": false}
```

Common aliases are accepted (`input`/`output`, `question`/`answer`, `request_id`, `created_at`). `feedback` can be `-1/0/1` or words such as `thumbs_down`. Invalid rows are skipped and reported with their row number, and re-ingesting a file adds no duplicates.

Emails and long digit sequences (phone, card and account numbers) are masked at ingest. This is a basic filter, not a PII guarantee: check what your logs contain before loading them, and keep them out of git (`data/` and `*.duckdb` are ignored).

## How cases are chosen

Prompts are vectorized with TF-IDF and grouped with k-means; `k` is picked by silhouette score unless you pass `-k`. Each cluster gets a score:

```
importance = 0.4 x relative volume + 0.4 x negative-feedback rate + 0.2 x error rate
```

The eval-set budget (`--limit`) is split across clusters in proportion to importance, with at least one case each. Inside a cluster, half the picks are problem cases (negative feedback or an error) and half are the most typical prompts. Prompts that repeat or nearly repeat another pick or an existing case (word overlap above 0.6) are skipped, so `--limit` is a ceiling: a round can return fewer cases than asked.

## How a run is judged

For each case, the judge gets the user prompt, the approved reference answer, the case's grading criteria and the model's output, and returns a 1-5 score with a rationale. A score of 4 or 5 passes.

When the run has a system prompt (`--system-file`), the judge reads it too, as the application context. Without it, a correct fact the model was given but the reference leaves out looks invented: in one run the judge docked an answer for saying a reset link lasts 1 hour, which the system prompt states. Pass `--no-judge-context` to judge without it.

A run judged with the context is stored with the judge name `<model> + app context`, so it is never mistaken for one judged without it. `evalgen compare` warns when the two runs had different judges, because the score changes may then come from the judge rather than the model: score the baseline again with the same judge before trusting the gate.

## The regression gate

`evalgen compare` exits 1 when any of these is true, so it can block a release in CI:

- a case that passed (score 4 or 5) now fails, or its score fell by `--case-drop` (default 2), on more than `--max-regressed-cases` cases (default 0)
- a cluster's mean score fell by `--cluster-drop` (default 0.5)
- the overall pass rate fell by more than `--pass-rate-drop` (default 5 points)

On a small set those rules are strict: with 18 cases, one case is 5.6 points of pass rate, so a single noisy verdict blocks a release. The report always counts the cases that flipped between pass and fail and gives a one-sided exact McNemar p-value for them; under 50 cases it also says how much one case moves the pass rate. To gate on that instead, pass `--min-significance 0.05`: the gate then fails only when the pass-rate drop is beyond `--pass-rate-drop` and significant at that level. Regressed cases and clusters are still listed for a person to read, but no longer fail the gate on their own. On 18 cases, at 0.05 it takes at least 5 flips from pass to fail, with none the other way, to fail.

A case whose model or judge call errored is counted as failed, so an API outage cannot pass the gate.

The Claude client retries dropped connections, rate limits and server errors up to 5 times with backoff. If cases still fail, score only those again instead of paying for the whole run:

```bash
evalgen retry --run <run-id> --llm claude --system-file <same file as the run>
```

The run keeps its id and every case that already has a score. A case that failed at the judge step is judged again on the output it already produced. Use the same judge and the same system prompt; the command checks both, the prompt against a SHA-256 stored with the run, and refuses a mismatch. If the run's judge read the context, the retry does too. Runs scored before the fingerprint existed have none, so their prompt cannot be checked. It exits 1 if any case still fails.

### Running the gate in GitHub Actions

[`examples/github-actions/regression-gate.yml`](examples/github-actions/regression-gate.yml) is a workflow to copy into `.github/workflows/`. On a pull request that changes the system prompt or the eval set, it:

1. loads the reviewed eval set into a fresh database with `evalgen import-evalset` (the inverse of `evalgen export`, so commit the exported file),
2. scores the base branch's system prompt and the pull request's, with the same model, judge and cases, and retries any case that failed with an API error,
3. runs `evalgen compare`, fails the job on a regression, and publishes the report in the job summary and as an artifact.

Scoring both versions in the same job costs two runs per pull request, but needs no stored database and guarantees both runs share the cases and the judge. It needs the `ANTHROPIC_API_KEY` repository secret, and skips pull requests from forks, which get no secrets. [`examples/sample_evalset.jsonl`](examples/sample_evalset.jsonl) is the synthetic 18-case set it points at; a real set comes from user logs, so check it for personal data before committing it.

The same steps run offline in the test suite with the stub LLM. The workflow itself has not been run on GitHub with the real API.

## Validating the judge

The regression gate is only as good as the judge behind it, so check the judge against a person before trusting it.

1. Score a run with the real judge: `evalgen score --llm claude --model <id>`.
2. Open the **Judge check** tab in the app and score at least 30 of that run's outputs yourself. The screen uses the judge's 1-5 rubric and hides the judge's score, so your labels are independent. The queue alternates between outputs the judge passed and failed, so stopping early still covers both.
   To label in a spreadsheet instead, write a blind sheet with `evalgen label-sheet --run <run-id> [--run <run-id> ...]`, fill the `your_score` column, and load it with `evalgen import-labels label_sheet.csv --labeler <name>`. Blank scores are skipped, and a bad score stops the import before anything is saved.
3. Read the result in the app, or in CI:

```bash
evalgen judge-agreement --run <run-id> --report judge_report.md   # exits 1 if not validated
```

The judge counts as validated when, over at least 30 labels with both passes and fails among them, pass/fail agreement is at least 85% and Cohen's kappa is at least 0.6. All three thresholds are flags. The report also gives exact and within-one agreement, weighted kappa, Spearman correlation, the bias (positive means the judge is more lenient than you), a confusion matrix, and every disagreement with the judge's rationale next to your note.

Watch false passes most: those are outputs the judge would let ship that you would not. If the judge disagrees with you in a consistent direction, fix the rubric or the grading criteria and score the run again.

## Limitations

- An LLM judge is noisy. A one-point change on one case is not evidence; the defaults only flag larger drops, and you should rerun before blocking a release on a single case. Agreement with one labeler also inherits that labeler's blind spots; two labelers on the same sample are better.
- The judge is not validated. One trial compared Claude Opus 5.5 as the judge with one person's labels on 30 outputs and missed both thresholds: 67% pass/fail agreement and a kappa of 0.32. The labels were not a clean reference either (the labeling rule changed partway, and some labels were revised after seeing the disagreements), so the trial says little about the judge itself. Run your own validation before gating releases on it.
- TF-IDF clustering groups prompts by vocabulary, so it separates topics well and paraphrases poorly. Swap in embeddings in `cluster.py` if your traffic needs it.
- The sample logs are synthetic (a fictional note-taking product).
- DuckDB allows one writing process per file. The CLI and the app open short-lived connections, but a long scoring run and a review click can still collide; retry if you see a lock error.
- On a small set, one case moves the pass rate by more than the default 5-point threshold, so a single noisy case can block a release unless you pass `--min-significance`. The other side of that: a significance gate on a small set only catches large regressions.

[ROADMAP.md](ROADMAP.md) lists what has been built from these and the smaller ideas still open.

## Development

```bash
pytest -q
```

The tests run the full pipeline against the stub LLM, and the Claude wrapper against a mocked HTTP transport, so they need no credentials and make no billed calls.

Developed and tested on Python 3.15 (Windows) with anthropic 2.17, pandas 3.1, pydantic 2.14, duckdb 2.0, streamlit 1.68 and scikit-learn 1.9; `pyproject.toml` pins those as minimums.

## License

MIT. See [LICENSE](LICENSE).
