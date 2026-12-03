"""Serve a model trained by this tool: the built-in `seqdesign-inference` tool ("SeqDesign Variant Scoring") as a `@tm.predictor`.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:

- tool_scripts/run-seqdesign-inference.sh and upstream `calc_logprobs_seqs_fr` (aaronkollasch/seqdesign-pytorch @
  f9391b2f, src/seqdesign_pt/scripts/calc_logprobs_seqs_fr.py, lines 67-135): score every query sequence under the saved
  model. The wrapper pins `--dropout-p 1.0`, which the scorer inverts (dropout_p = 1 - 1.0 = 0.0), so scoring is
  deterministic; `--num-samples 1`, `--minibatch-size 100`, protein alphabet.
- get_inputs.py `_seqdesign_clean_fasta` (via data_prep.clean_fasta): the query FASTA is normalised before upstream's reader,
  which silently drops any record with a character outside the alphabet.

The scorer script hard-codes `working_dir='..'` and reads `../sess/<name>.pth`, so the built-in wrapper had to run it from a
subdirectory of a staged tree. Here the same steps run through the vendored Python API instead, on the artifact directory
directly. The checkpoint is self-describing (dims, hyperparameters and weights are in the .pth), so nothing else is needed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import tamarind as tm

import data_prep

VENDOR = Path(__file__).resolve().parent / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

# run-seqdesign-inference.sh
MINIBATCH_SIZE = 100
NUM_SAMPLES = 1
ALPHABET_TYPE = "protein"
# `--dropout-p 1.0` to calc_logprobs_seqs_fr, which applies dropout_p = 1 - args.dropout_p.
SCORER_DROPOUT_ARG = 1.0
COLUMNS = ("name", "sequence", "bitperchar", "mean", "forward", "reverse")


def newest_checkpoint(directory: Path) -> Path:
    """The newest `*.pth` by modification time, as the wrapper chooses (`ls -t model/*.pth | head -1`)."""
    candidates = sorted(directory.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"The selected trained model contains no SeqDesign checkpoint (.pth) in {directory}.")
    return candidates[0]


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    task="score",
    inputs=[
        {
            "name": "fastaFile",
            "type": "file",
            "extension": ["fasta"],
            "required": True,
            "displayName": "Query Sequences",
            "descr": "FASTA file of sequences to score against your trained model. Sequences may include insertions and "
            "deletions.",
        },
    ],
    outputs={
        "name": "string",
        "sequence": "sequence",
        "bitperchar": "number",
        "mean": "number",
        "forward": "number",
        "reverse": "number",
    },
)
class SeqDesignPredictor:
    def load(self, artifact_dir: str | os.PathLike[str]) -> None:
        import torch
        from seqdesign_pt import autoregressive_model

        self.checkpoint_path = newest_checkpoint(Path(artifact_dir))
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        model = autoregressive_model.AutoregressiveFR(
            dims=checkpoint["model_dims"],
            hyperparams=checkpoint["model_hyperparams"],
            dropout_p=1 - SCORER_DROPOUT_ARG,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        self.model = model.to(self.device)
        print("Num parameters:", self.model.parameter_count())

    def predict(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        from seqdesign_pt import autoregressive_train, data_loaders

        query = inputs.get("fastaFile") or os.environ.get("fastaFile")
        if not query or not Path(query).is_file():
            raise FileNotFoundError(f"query FASTA not found (fastaFile={query!r})")
        with tempfile.TemporaryDirectory(prefix="seqdesign-query-") as tmp:
            cleaned = Path(tmp) / "query.fasta"
            expected = data_prep.clean_fasta(query, cleaned, "query")
            dataset = data_loaders.FastaDataset(
                batch_size=MINIBATCH_SIZE,
                working_dir=".",
                dataset=str(cleaned),
                matching=True,
                unlimited_epoch=False,
                alphabet_type=ALPHABET_TYPE,
            )
            loader = data_loaders.GeneratorDataLoader(dataset, num_workers=0, pin_memory=True)
            trainer = autoregressive_train.AutoregressiveTrainer(model=self.model, data_loader=None, device=self.device)
            # model_eval=False: as the scorer calls it, the model stays in train mode; with dropout 0 and no batch norm
            # that is deterministic.
            output = trainer.test(loader, model_eval=False, num_samples=NUM_SAMPLES)
        rows = [
            {
                "name": str(output["name"][i]),
                "sequence": str(output["sequence"][i]),
                "bitperchar": float(output["bitperchar"][i]),
                "mean": float(output["mean"][i]),
                "forward": float(output["forward"][i]),
                "reverse": float(output["reverse"][i]),
            }
            for i in range(len(output["name"]))
        ]
        if len(rows) != expected:
            # upstream's reader drops records it cannot encode; the cleaner already refuses those, so this is a guard.
            raise RuntimeError(f"scored {len(rows)} of {expected} query sequences")
        return rows
