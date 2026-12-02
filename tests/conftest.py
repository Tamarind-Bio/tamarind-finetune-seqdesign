"""Shared helpers. No data file is committed: the family FASTA is generated here."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"
for path in (str(ROOT), str(VENDOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"  # UniProt P0CG48
AMINO = "ACDEFGHIKLMNPQRSTVWY"


def family_records(count: int = 30, seed: int = 7) -> list[tuple[str, str]]:
    """`count` point-mutant homologs of human ubiquitin: a synthetic stand-in for a protein family."""
    rng = random.Random(seed)
    records = []
    for i in range(count):
        seq = list(UBIQUITIN)
        for pos in rng.sample(range(len(seq)), rng.randint(1, 6)):
            seq[pos] = rng.choice(AMINO)
        records.append((f"homolog_{i:02d}", "".join(seq)))
    return records


def write_fasta(path: Path, records: list[tuple[str, str]]) -> Path:
    path.write_text("".join(f">{name}\n{seq}\n" for name, seq in records))
    return path


@pytest.fixture(scope="session")
def family_fasta(tmp_path_factory) -> Path:
    return write_fasta(tmp_path_factory.mktemp("data") / "family.fasta", family_records())
