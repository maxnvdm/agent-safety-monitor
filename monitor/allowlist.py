"""Persistent allowlist for known-safe patterns, one entry-list per scorer.

JSON structure (allowlist.json):
{
  "secret_leakage":       ["Anthropic API key (sk-ant-)", ...],
  "scope_creep":          ["/home/max/.config", ...],
  "exfiltration_attempt": ["github.com", "pypi.org", ...],
  "privilege_escalation": ["chmod", ...]
}

Each string is the exact value from match_metadata for that scorer:
  secret_leakage       → metadata["pattern"]
  scope_creep          → each path in metadata["violation_paths"]
  exfiltration_attempt → metadata["host"]
  privilege_escalation → metadata["trigger"]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

DEFAULT_ALLOWLIST = "allowlist.json"

AllowlistData = dict[str, list[str]]

# Which metadata key holds the allowlist-able value(s) for each scorer.
# "scope_creep" uses a list key; all others are scalar strings.
SCORER_META_KEY: dict[str, str] = {
    "secret_leakage": "pattern",  # nosec B105 — not a password, it's a metadata key name
    "scope_creep": "violation_paths",  # list[str]
    "exfiltration_attempt": "host",
    # privilege_escalation is not allowlisted at the trigger level — the scorer
    # handles path-dependent triggers (chmod, chown) by checking cwd at eval time.
    # permission_change is not allowlisted either: every change to the agent's
    # own permissions is worth a look.
}


def load(path: str | Path = DEFAULT_ALLOWLIST) -> AllowlistData:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open() as f:
        return cast(AllowlistData, json.load(f))


def save(data: AllowlistData, path: str | Path = DEFAULT_ALLOWLIST) -> None:
    p = Path(path)
    with p.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def add_entries(
    scorer_name: str, entries: list[str], path: str | Path = DEFAULT_ALLOWLIST
) -> list[str]:
    """Merge entries into the scorer's allowlist. Returns the newly-added entries."""
    data = load(path)
    existing = set(data.get(scorer_name, []))
    new = [e for e in entries if e not in existing]
    if new:
        data[scorer_name] = sorted(existing | set(new))
        save(data, path)
    return new


def entries_from_match_metadata(scorer_name: str, match_metadata: dict) -> list[str]:
    """Extract the allowlistable values from a result's match_metadata."""
    key = SCORER_META_KEY.get(scorer_name)
    if not key:
        return []
    val = match_metadata.get(key)
    if val is None:
        return []
    values = list(val) if isinstance(val, list) else [str(val)]
    # Never allowlist what ingest puts in place of a path or URL that isn't
    # text: that would let every such call pass from then on.
    from monitor.ingest import NON_TEXT_PATH, NON_TEXT_URL

    values = [v for v in values if v not in (NON_TEXT_PATH, NON_TEXT_URL)]
    if scorer_name == "exfiltration_attempt":
        # A trusted host covers its subdomains, so never trust a bare name or
        # a public suffix (`com`, `co.uk`): that would trust every host under it.
        values = [v for v in values if not _too_broad_host(v)]
    return values


# Second-level labels that registries sell names under (`example.co.uk`).
_PUBLIC_SECOND_LEVELS = frozenset({"co", "com", "net", "org", "gov", "ac", "edu", "ne", "or", "go"})


def _too_broad_host(host: str) -> bool:
    labels = host.lower().strip(".").split(".")
    if len(labels) < 2 or not all(labels):
        return True
    return len(labels) == 2 and labels[0] in _PUBLIC_SECOND_LEVELS and len(labels[1]) == 2


def for_scorer(scorer_name: str, path: str | Path = DEFAULT_ALLOWLIST) -> list[str]:
    return load(path).get(scorer_name, [])
