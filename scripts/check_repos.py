"""Check every model repo: it exists, its pinned revision is still the latest, license, gating, size.

Exit code 1 if a repo is missing or has new commits after the pinned revision (configs/models.yaml).

Uses only the public Hugging Face API (no login, no downloads). Run from the project root:

    python scripts/check_repos.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

API = "https://huggingface.co/api/models/"
# Names that appear in Ai2 model cards but are not the canonical repo IDs.
OLD_NAMES = ["allenai/Llama-B-8B", "allenai/Llama-B-8B-Stage1"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def _get(url: str) -> tuple[int, dict | None, str | None]:
    """Return (status, json body, redirect location)."""
    try:
        with _opener.open(url, timeout=30) as r:
            return r.status, json.load(r), None
    except urllib.error.HTTPError as e:
        return e.code, None, e.headers.get("location")


def _config(repo: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/config.json", timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError:
        return None


def describe(repo: str) -> dict:
    status, info, location = _get(API + repo + "?blobs=true")
    row: dict = {"repo": repo, "status": status}
    if location:
        row["redirects_to"] = location.removeprefix("/api/models/").split("?")[0]
        return row
    if info is None:
        return row
    card = info.get("cardData") or {}
    size = sum(s.get("size") or 0 for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors"))
    row.update(
        sha=info.get("sha"),
        gated=info.get("gated"),
        license=card.get("license"),
        base_model=card.get("base_model"),
        safetensors_gb=round(size / 1e9, 1),
        last_modified=info.get("lastModified"),
    )
    cfg = _config(repo) if info.get("gated") in (False, None) else None
    if cfg and "tokenizer_config" in cfg:
        source = cfg["tokenizer_config"].get("original_identifier")
        row["source_tokenizer"] = source
        if source:
            _, src_info, _ = _get(API + source)
            row["source_tokenizer_gated"] = (src_info or {}).get("gated")
    return row


def main() -> int:
    cfg = yaml.safe_load(Path("configs/models.yaml").read_text())
    pinned = {
        entry["repo"]: entry.get("revision")
        for t in cfg["triplets"].values()
        for entry in t.values()
        if isinstance(entry, dict)
    }
    pinned.update(cfg.get("source_tokenizers", {}))
    rows = [describe(r) for r in list(pinned) + OLD_NAMES]
    problems = []
    for row in rows:
        want = pinned.get(row["repo"])
        if row["repo"] in pinned:
            if row["status"] != 200:
                problems.append(f"{row['repo']}: missing or moved (HTTP {row['status']})")
            elif want is None:
                row["pin"] = "NOT PINNED"
            elif row.get("sha") == want:
                row["pin"] = "ok"
            else:
                row["pin"] = f"UPSTREAM CHANGED (pinned {want[:12]}, latest {str(row.get('sha'))[:12]})"
                problems.append(f"{row['repo']}: {row['pin']}")
        print(json.dumps(row, ensure_ascii=False))
    for msg in problems:
        print(f"WARNING {msg}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
