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
    kind: str  # "subword" | "byte" (Bolmo family) | "hat" (TFree-HAT, bytebench.hat)
    revision: str | None = None  # pinned commit; None = latest

    @property
    def name(self) -> str:
        return f"{self.triplet}-{self.role}"


def load_specs(path: str | Path = "configs/models.yaml", triplets=None, roles=ROLES) -> list[ModelSpec]:
    """The models of ``triplets`` (default: all) in ``roles``. A set may lack a role (TFree-HAT has no Stage-1 model;
    a model trained from scratch has no parent): its absent roles are skipped, but each set must give one model."""
    cfg = yaml.safe_load(Path(path).read_text())["triplets"]
    specs = []
    for triplet in triplets or cfg:
        found = [role for role in roles if role in cfg[triplet]]
        if not found:
            raise ValueError(f"{triplet} has none of the roles {list(roles)}")
        for role in found:
            entry = cfg[triplet][role]
            specs.append(ModelSpec(triplet, role, entry["repo"], entry["kind"], entry.get("revision")))
    return specs
