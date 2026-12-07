"""Synthetic production logs for the demo and tests.

Everything here is invented: a support assistant for a fictional note-taking
product. Negative feedback and errors are concentrated in a few topics so the
importance ranking in step 02 has a signal to find.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

# topic -> (prompt templates, answer, negative-feedback rate, error rate, relative volume)
TOPICS = {
    "refund": (
        [
            "How do I get a refund for my {plan} plan?",
            "I was charged twice for the {plan} plan, can I get a refund?",
            "I want a refund, I only used the {plan} plan for {n} days.",
            "What is your refund policy for {plan} subscriptions?",
            "Can you refund my last payment? I'm on the {plan} plan.",
        ],
        "Refunds are available within 30 days of a payment. Open Settings > Billing > Payment "
        "history, pick the charge and choose Request refund. Duplicate charges are refunded in "
        "full automatically within 5 business days.",
        0.45, 0.02, 1.0,
    ),
    "password": (
        [
            "I forgot my password, how do I reset it?",
            "The password reset email never arrives, what should I do?",
            "How can I change my password on the {device} app?",
            "My password reset link says it expired.",
            "Can I reset the password for my account without access to my email?",
        ],
        "Use Forgot password on the sign-in screen and we will email a reset link that is valid "
        "for 1 hour. If it does not arrive, check spam and confirm you are using the address the "
        "account was created with.",
        0.08, 0.01, 1.4,
    ),
    "rate_limit": (
        [
            "I'm getting 429 errors from the API when calling the {endpoint} endpoint.",
            "What are the API rate limits on the {plan} plan?",
            "The API returns too many requests after {n} calls, how do I raise the limit?",
            "How should I handle 429 rate limit responses from the {endpoint} endpoint?",
        ],
        "The API allows 60 requests per minute on Free and 600 on Pro and Team. A 429 response "
        "includes a Retry-After header: wait that many seconds and retry with exponential "
        "backoff. Higher limits are available on the Team plan on request.",
        0.30, 0.12, 0.6,
    ),
    "export": (
        [
            "How do I export all my notes to {format}?",
            "Can I download a backup of my notes as {format}?",
            "Is there a way to export a single notebook to {format}?",
            "Export to {format} fails for large notebooks.",
        ],
        "Go to Settings > Data > Export, choose the notebooks and a format (Markdown, PDF or "
        "HTML), and we email a download link when the archive is ready. Large exports can take "
        "up to an hour.",
        0.12, 0.06, 0.8,
    ),
    "team": (
        [
            "How do I invite a teammate to my workspace?",
            "Can I add {n} more seats to my {plan} plan?",
            "How do I remove a member from my team workspace?",
            "What permissions does a guest have in a shared notebook?",
        ],
        "Workspace admins can invite people from Settings > Members > Invite. Each member uses "
        "one seat; add seats under Settings > Billing. Guests can read and comment on notebooks "
        "shared with them but cannot create notebooks.",
        0.05, 0.0, 0.9,
    ),
    "sync": (
        [
            "My notes are not syncing between my {device} and the web app.",
            "Sync has been stuck for {n} hours on my {device}.",
            "I see a sync conflict on a note, which version is kept?",
            "Changes I made offline on my {device} disappeared after syncing.",
        ],
        "Check that you are signed in to the same account on both devices and that the app is "
        "up to date, then pull down to force a sync. When two edits conflict we keep both: the "
        "other version is saved as a conflict copy in the same notebook.",
        0.25, 0.04, 0.7,
    ),
}

FILL = {
    "plan": ["Free", "Pro", "Team"],
    "device": ["iPhone", "Android", "Mac", "Windows"],
    "endpoint": ["/notes", "/search", "/notebooks", "/export"],
    "format": ["PDF", "Markdown", "HTML"],
}
OPENERS = ["", "", "", "Hi, ", "Hello! ", "Quick question: ", "Urgent - "]
CLOSERS = ["", "", "", " Thanks.", " Please help.", " This is blocking my team."]


def generate_logs(n: int = 300, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    topics = list(TOPICS)
    weights = [TOPICS[t][4] for t in topics]
    start = datetime(2026, 11, 1)
    rows = []
    for i in range(n):
        templates, answer, neg_rate, err_rate, _ = TOPICS[rng.choices(topics, weights)[0]]
        prompt = rng.choice(templates).format(
            n=rng.randint(2, 40), **{k: rng.choice(v) for k, v in FILL.items()}
        )
        error = rng.random() < err_rate
        roll = rng.random()
        feedback = -1 if roll < neg_rate else (1 if roll > 0.75 else None)
        rows.append(
            {
                "id": f"log_{i:05d}",
                "timestamp": (start + timedelta(minutes=17 * i)).isoformat(),
                "prompt": rng.choice(OPENERS) + prompt + rng.choice(CLOSERS),
                "response": "Something went wrong. Please try again later." if error else answer,
                "model": "prod-assistant-v1",
                "latency_ms": round(rng.uniform(400, 4000), 1),
                "feedback": -1 if error else feedback,
                "error": error,
            }
        )
    return rows


def write_sample_logs(path: str | Path, n: int = 300, seed: int = 7) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_logs(n, seed)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return len(rows)
