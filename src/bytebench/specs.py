"""Model specs from configs/models.yaml. No torch import, so CPU-only scripts can use it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROLES = ("parent", "stage1", "final")


@dataclass(frozen=True)
class ModelSpec:
    triplet: str
    role: str
    repo: str
    kind: str  # "subword" | "byte"
    revision: str | None = None  # pinned commit; None = latest

    @property
    def name(self) -> str:
        return f"{self.triplet}-{self.role}"


def load_specs(path: str | Path = "configs/models.yaml", triplets=None, roles=ROLES) -> list[ModelSpec]:
    cfg = yaml.safe_load(Path(path).read_text())["triplets"]
    specs = []
    for triplet in triplets or cfg:
        for role in roles:
            entry = cfg[triplet][role]
            specs.append(ModelSpec(triplet, role, entry["repo"], entry["kind"], entry.get("revision")))
    return specs
