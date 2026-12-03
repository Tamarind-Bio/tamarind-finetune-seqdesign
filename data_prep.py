"""FASTA preparation and the wrapper's setting rules for seqdesign-finetune and its predictor.

Ported, not redesigned. Sources (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8):

- get_inputs.py `_seqdesign_clean_fasta` (lines 16201-16277), `seqdesign_finetune` (16279-16294) and `seqdesign_inference`
  (16296-16306): normalise and validate the FASTA before SeqDesign sees it, because upstream drops bad records silently.
- tool_scripts/run-seqdesign-finetune.sh: how the checkpoint interval is derived when it is not set.
"""

from __future__ import annotations

import os
import re

# The 20 canonical amino acids (get_inputs.py SEQDESIGN_ALPHABET).
ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
# get_inputs.seqdesign_finetune: a family model needs many homologs; fewer silently yields a useless one.
MIN_TRAINING_SEQUENCES = 20


class InputError(ValueError):
    """The user's FASTA or settings cannot be used. The message is shown to them."""


def clean_fasta(src: str | os.PathLike[str], dst: str | os.PathLike[str], what: str, check_header_weights: bool = False) -> int:
    """Normalise and validate a FASTA for SeqDesign, which fails silently in several ways. Returns the record count.

    Upstream keeps only the 20 canonical uppercase residues and DROPS any other record with no warning, so the output just
    has fewer rows than the input. Since this pass rewrites the file anyway, it first applies the normalisations that are
    lossless for an alignment-free model (case, alignment gaps, internal whitespace, a trailing stop) rather than rejecting
    inputs a customer plausibly already has, and only then rejects what genuinely cannot be represented.
    """
    records: list[tuple[str, str]] = []
    name: str | None = None
    seq: list[str] = []
    # A cp1252 / latin-1 export raises UnicodeDecodeError on a bare open().
    with open(src, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(seq)))
                name, seq = line[1:].strip(), []
            elif name is None:
                # The built-in tool's cleaner (and this one, before) discarded text ahead of the first header together with the
                # record it belonged to, so the run trained or scored on fewer sequences than were uploaded.
                bom = " The file starts with a byte-order mark: save it as plain UTF-8." if line.startswith("\ufeff") else ""
                raise InputError(
                    f"Line {number} of your {what} FASTA is sequence text before the first header ({line[:40]!r}). Every "
                    f"sequence needs a header line that starts with '>'. Add the missing header or remove the stray "
                    f"lines and resubmit.{bom}"
                )
            else:
                seq.append(line)
    if name is not None:
        records.append((name, "".join(seq)))

    if not records:
        raise InputError(f"No sequences found in the uploaded {what} FASTA.")

    cleaned: list[tuple[str, str]] = []
    empty: list[tuple[str, str]] = []
    for rec_name, rec_seq in records:
        s = re.sub(r"[\s\-.]", "", rec_seq).upper().rstrip("*")
        (empty if not s else cleaned).append((rec_name or "<unnamed>", s))
    if empty:
        raise InputError(
            f"{len(empty)} record(s) in your {what} FASTA have a header but no sequence "
            f"(first: {empty[0][0]}). Remove them and resubmit."
        )

    bad = []
    for rec_name, rec_seq in cleaned:
        offending = sorted(set(rec_seq) - ALPHABET)
        if offending:
            bad.append((rec_name, "".join(offending)))
    if bad:
        shown = "; ".join(f"{n} contains {c}" for n, c in bad[:5])
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise InputError(
            f"SeqDesign accepts only the 20 standard amino acids (ACDEFGHIKLMNPQRSTVWY). "
            f"{len(bad)} of {len(cleaned)} sequences in your {what} file contain other "
            f"characters: {shown}{more}. Gaps, lowercase and a trailing stop are handled "
            f"automatically; anything else (X, B, Z, U) must be removed."
        )

    # Training reads a per-sequence SAMPLING WEIGHT out of the header: if the last colon-delimited field of the FIRST header
    # parses as a float, upstream switches the whole run into weighted mode and samples proportionally to that number.
    # Numeric headers (a GI number, a bare index) therefore train a silently wrong model that still completes, and a mixed
    # file dies on an uncaught ValueError.
    if check_header_weights and cleaned:
        try:
            float(cleaned[0][0].rsplit(":", 1)[-1])
        except ValueError:
            pass
        else:
            raise InputError(
                f"The first header in your {what} FASTA ({cleaned[0][0]}) ends in a number, "
                f"which SeqDesign reads as a per-sequence sampling weight and would train on "
                f"a reweighted set. Give the sequences non-numeric names and resubmit."
            )

    with open(dst, "w") as handle:
        for rec_name, rec_seq in cleaned:
            handle.write(f">{rec_name}\n{rec_seq}\n")
    print(f"{what}: wrote {len(cleaned)} validated sequences to {dst}")
    return len(cleaned)


def require_family_size(n: int) -> None:
    """The model learns a family's constraints from many homologs; a handful cannot support a 1.3M-parameter
    autoregressive model and silently yields a useless one (get_inputs.py:16288-16294)."""
    if n < MIN_TRAINING_SEQUENCES:
        raise InputError(
            f"SeqDesign trains a model of one protein family and needs a set of homologous "
            f"sequences, not a single protein. Your file has {n}; supply at least {MIN_TRAINING_SEQUENCES} "
            f"(the published models were trained on thousands)."
        )


def snapshot_interval(raw: object, iterations: int) -> int:
    """The checkpoint interval run-seqdesign-finetune.sh passes to upstream.

    Unset (or "None", the literal an unset optional arrives as, or zero, or anything that is not a positive integer) scales
    with the run, mirroring upstream's own num_iterations // 10; a fractional value is truncated; at least 1, because
    upstream evaluates `step % interval`.
    """
    text = "" if raw is None else str(raw).strip()
    if text in ("None", "null"):
        text = ""
    text = text.split(".", 1)[0]
    value = int(text) if re.fullmatch(r"[0-9]+", text) and int(text) > 0 else iterations // 10
    return max(value, 1)
