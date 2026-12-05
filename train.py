"""SeqDesign family-model training on Tamarind: the built-in `seqdesign-finetune` tool as a custom tool with live tracking.

Runs the vendored upstream `run_autoregressive_fr` (aaronkollasch/seqdesign-pytorch @ f9391b2f, vendor/seqdesign_pt/,
unchanged) with the same arguments the built-in wrapper passes: channels 48, random seed 11, protein alphabet, and the
iteration count, checkpoint interval, batch size and dropout from the form. The model trains from scratch on the user's
homologs (there is no base model).

What this file adds is reporting. Upstream prints `loss, ce_loss, bitperchar` every 500 steps (the mean since the previous
line) from `TensorboardLogger.log_loss`; this module wraps that call (and the trainer's `save_state`) so the same numbers
also go to `tm.log`, and every checkpoint upstream writes is recorded with `tm.checkpoint`.

There is NO held-out data: upstream's `validate()` returns (0.0, 0.0) and is never called. The only signal is the training
loss, so the objective is `train/bitperchar` (min) and the registered model is the saved snapshot with the lowest one.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import data_prep

# Pinned by the built-in wrapper, not settable (the scoring CSV of the built-in tool embedded them in its column names).
CHANNELS = 48
R_SEED = 11
ALPHABET_TYPE = "protein"
# TensorboardLogger(log_interval=500) in upstream run_autoregressive_fr.py: how often a loss line is printed.
LOG_INTERVAL = 500
OBJECTIVE_METRIC = "train/bitperchar"
UPSTREAM = "aaronkollasch/seqdesign-pytorch@f9391b2f4689827d7d2993d00830fbe2f406676a"
MODEL_FILE = "seqdesign_model.pth"


@tm.training_run(
    gpu="T4",
    memory="24Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "numIterations": tm.Int(25000, 1000, 150000, description="Number of training steps"),
        "snapshotInterval": tm.Int(
            None, 500, 50000, description="How often to save a checkpoint, in training steps. Blank scales with the run."
        ),
        "dropoutP": tm.Float(0.5, 0.0, 0.9, description="Probability of zeroing a unit during training"),
        "batchSize": tm.Int(30, 1, 100, description="Sequences per training step"),
    },
    objective=("train/bitperchar", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "train/bitperchar"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/ce_loss"},
        {"type": "distribution", "metric": "train/bitperchar"},
        {"type": "scatter", "metric": "train/bitperchar", "x": "dropoutP"},
        {"type": "scatter", "metric": "train/bitperchar", "x": "numIterations"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    iterations = int(hp["numIterations"])
    snapshot = data_prep.snapshot_interval(hp.get("snapshotInterval"), iterations)
    batch_size = int(hp["batchSize"])
    dropout = float(hp["dropoutP"])

    fasta = os.environ.get("fastaFile")
    if not fasta or not Path(fasta).is_file():
        raise FileNotFoundError(f"training FASTA not found (fastaFile={fasta!r})")
    work = Path(os.environ.get("SEQDESIGN_WORK_DIR") or tempfile.mkdtemp(prefix="seqdesign-"))
    work.mkdir(parents=True, exist_ok=True)
    train_fasta = work / "train.fasta"
    count = data_prep.clean_fasta(fasta, train_fasta, "training", check_header_weights=True)
    data_prep.require_family_size(count)
    # No validation split exists: every sequence trains the model.
    tm_track.log_dataset_safe(
        [line.strip() for line in train_fasta.read_text().splitlines() if not line.startswith(">")], "train",
        name="all training sequences",
    )

    from seqdesign_pt import autoregressive_train, model_logging
    from seqdesign_pt.scripts import run_autoregressive_fr

    # There are no pretrained weights to name (the image bakes none): record the architecture that is trained.
    tm.base_model("seqdesign-autoregressive")

    tracker = Tracker(
        batch_size=batch_size,
        sidecar={
            "tool": "seqdesign-finetune",
            "upstream": UPSTREAM,
            "channels": CHANNELS,
            "rSeed": R_SEED,
            "alphabetType": ALPHABET_TYPE,
            "numIterationsRequested": iterations,
            "snapshotInterval": snapshot,
            "batchSize": batch_size,
            "dropoutP": dropout,
            "trainSequences": count,
        },
    )
    install_hooks(tracker, model_logging.TensorboardLogger, autoregressive_train.AutoregressiveTrainer)

    # The same command line the built-in wrapper builds (run-seqdesign-finetune.sh).
    sys.argv = [
        "run_autoregressive_fr",
        "--dataset", str(train_fasta),
        "--num-iterations", str(iterations),
        "--snapshot-interval", str(snapshot),
        "--channels", str(CHANNELS),
        "--r-seed", str(R_SEED),
        "--batch-size", str(batch_size),
        "--dropout-p", str(dropout),
        "--alphabet-type", ALPHABET_TYPE,
    ]
    run_autoregressive_fr.main(working_dir=str(work / "work"))
    tracker.finish()


class Tracker:
    """Turns upstream's loss windows into curves and its snapshots into checkpoints.

    Upstream accumulates loss, ce_loss and bitperchar and prints their MEAN since the previous line every 500 steps (and for
    steps 1 to 9). Each such window is logged at its step. A snapshot (saved at 1000, 2500, 5000, ... and every
    snapshotInterval steps) is recorded with `tm.checkpoint` using the window that ends at its step, so the checkpoint's
    metrics are the numbers logged at its step."""

    def __init__(self, *, batch_size: int, sidecar: dict) -> None:
        self.batch_size = batch_size
        self.sidecar = dict(sidecar)
        self.best = tm_track.Best(OBJECTIVE_METRIC, mode="min")
        self.window: tuple[int, dict[str, float]] | None = None  # the last window upstream printed
        self.pending: tuple[int, Path] | None = None  # a snapshot saved at this step, to checkpoint after the step's log
        self.saved = False

    def on_window(self, step: int, values: dict[str, float], n_eff: float) -> None:
        metrics = {
            "train/loss": values["loss"],
            "train/ce_loss": values["ce_loss"],
            "train/bitperchar": values["bitperchar"],
            # epochs of the (weighted) family size, as the built-in tool's history.json axis (seqdesign_history.py)
            "epoch": step * self.batch_size / n_eff,
        }
        tm_track.log(metrics, step=step)
        self.window = (step, metrics)

    def on_snapshot(self, step: int, path: Path) -> None:
        if step > 0:  # upstream also saves the untrained model at step 0
            self.pending = (step, Path(path))

    def after_step(self, step: int, logger, n_eff: float) -> None:
        """Called after upstream's own logging for `step`."""
        if self.pending is None or self.pending[0] != step:
            return
        _, snapshot = self.pending
        self.pending = None
        if self.window is not None and self.window[0] == step:
            metrics = self.window[1]
        elif logger.accumulator.log_interval > 0:
            # A snapshot between two loss lines (an interval that is not a multiple of 500): the mean since the last line.
            values = logger.accumulator.values
            self.on_window(step, values, n_eff)
            metrics = self.window[1]
        else:
            return
        if not self.best.update(metrics, step) and self.saved:
            return
        log_file = snapshot.parent / "log.txt"

        def save_fn(path: Path) -> None:
            shutil.copy2(snapshot, path / MODEL_FILE)
            if log_file.is_file():
                shutil.copy2(log_file, path / "training_log.txt")

        tm_track.save_checkpoint(step, metrics, save_fn, sidecar={**self.sidecar, "step": step})
        self.saved = True

    def finish(self) -> None:
        if not self.saved:
            raise RuntimeError("training finished without recording a snapshot; no model to register")
        tm_track.log_final({OBJECTIVE_METRIC: self.best.value}, self.best.step)


def install_hooks(tracker: Tracker, logger_cls, trainer_cls) -> None:
    """Wrap three upstream methods; each calls the original first, so printing, TensorBoard events and snapshots are unchanged."""
    original_log_loss = logger_cls.log_loss
    original_log = logger_cls.log
    original_save_state = trainer_cls.save_state

    def log_loss(self, current_step):
        original_log_loss(self, current_step)
        tracker.on_window(current_step, self.accumulator.values, self.trainer.loader.dataset.n_eff)

    def log(self, current_step, current_losses, current_grad_norm, load_time=0.0):
        original_log(self, current_step, current_losses, current_grad_norm, load_time)
        tracker.after_step(current_step, self, self.trainer.loader.dataset.n_eff)

    def save_state(self, last_batch=None):
        original_save_state(self, last_batch)
        name = self.params["snapshot_name"]
        path = Path(f"{self.params['snapshot_path']}/{name}/{name}.ckpt-{self.model.step}.pth")
        tracker.on_snapshot(self.model.step, path)

    logger_cls.log_loss = log_loss
    logger_cls.log = log
    trainer_cls.save_state = save_state


if __name__ == "__main__":
    main()
