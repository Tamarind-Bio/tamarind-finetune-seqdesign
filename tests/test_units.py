"""Unit tests: input preparation, the wrapper's setting rules, and the tracking hooks driven by upstream's real logger."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import data_prep
import train
from data_prep import InputError

# --------------------------------------------------------------------------------------------- FASTA preparation


def clean(tmp_path, text, **kwargs):
    src, dst = tmp_path / "in.fasta", tmp_path / "out.fasta"
    src.write_text(text)
    count = data_prep.clean_fasta(src, dst, "training", **kwargs)
    return count, dst.read_text()


def test_lossless_normalisations_are_applied(tmp_path):
    # case, alignment gaps, internal whitespace/newlines, a trailing stop
    count, out = clean(tmp_path, ">a desc\nmkt-ll.v\nGG*\n>b\n AC D \n")
    assert count == 2
    assert out == ">a desc\nMKTLLVGG\n>b\nACD\n"


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "No sequences found"),
        (">a\nMKT\n>b\n>c\nGG\n", "have a header but no sequence"),
        (">a\nMKTXZ\n>b\nGG\n", "20 standard amino acids"),
        (">a\nMKT\n>b\nBGG\n", "b contains B"),
        # the first record is missing its '>' (or the file starts with a stray line): refused, not dropped with its record
        ("MKT\n>b\nGG\n>c\nAC\n", "Line 1 .* sequence text before the first header"),
        ("\n; a comment\n>a\nMKT\n", "Line 2 .* before the first header"),
        ("\ufeff>a\nMKT\n>b\nGG\n", "byte-order mark"),
    ],
)
def test_input_refusals(tmp_path, text, message):
    with pytest.raises(InputError, match=message):
        clean(tmp_path, text)


def test_bitperchar_is_in_nats_and_the_readme_says_so():
    """Upstream's `bitperchar` is log_softmax + nll_loss (natural log) and is never divided by ln 2, so it is in nats. The
    README (training series and predictions.csv column) must not call it bits."""
    import math
    from pathlib import Path

    import torch
    from seqdesign_pt.autoregressive_model import Autoregressive

    logits = torch.zeros(2, 20, 1, 5)  # a model that is uniform over 20 residues, 5 positions
    target = torch.nn.functional.one_hot(torch.zeros(2, 1, 5, dtype=torch.long), 20).permute(0, 3, 1, 2).float()
    out = Autoregressive.reconstruction_loss(logits, target, torch.ones(2, 1, 1, 5))
    assert out["bitperchar"].item() == pytest.approx(math.log(20), rel=1e-6)  # 2.996 nats; 4.322 would be bits

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    rows = [line for line in readme.splitlines() if line.startswith("| `train/bitperchar`")]
    assert len(rows) == 1 and "in nats" in rows[0]
    assert "per residue in bits" not in readme and "`bitperchar` is the cross-entropy per residue, in nats" in readme


@pytest.mark.parametrize("header, refused", [("fam:12", True), ("1234", True), ("fam:1e3", True), ("fam", False), ("a:b", False)])
def test_numeric_first_header_is_a_sampling_weight_for_training_only(tmp_path, header, refused):
    text = f">{header}\nMKT\n>other\nGG\n"
    if refused:
        with pytest.raises(InputError, match="sampling weight"):
            clean(tmp_path, text, check_header_weights=True)
    else:
        assert clean(tmp_path, text, check_header_weights=True)[0] == 2
    assert clean(tmp_path, text)[0] == 2  # the query side does not apply the rule


@pytest.mark.parametrize("n, ok", [(0, False), (19, False), (20, True), (500, True)])
def test_training_needs_a_family(n, ok):
    if ok:
        data_prep.require_family_size(n)
    else:
        with pytest.raises(InputError, match="at least 20"):
            data_prep.require_family_size(n)


# Expected values are what run-seqdesign-finetune.sh computes for SNAP.
@pytest.mark.parametrize(
    "raw, iterations, expected",
    [
        (None, 25000, 2500),
        ("", 25000, 2500),
        ("None", 25000, 2500),
        ("null", 25000, 2500),
        ("0", 25000, 2500),
        ("abc", 25000, 2500),
        ("-5", 25000, 2500),
        (1000, 25000, 1000),
        ("1000", 25000, 1000),
        (7500.9, 25000, 7500),  # truncated, not rounded
        ("500.0", 25000, 500),
        (None, 5, 1),  # 5 // 10 = 0, and upstream evaluates step % interval
        (None, 1000, 100),
    ],
)
def test_snapshot_interval_follows_the_wrapper(raw, iterations, expected):
    assert data_prep.snapshot_interval(raw, iterations) == expected


# --------------------------------------------------------------------------------------------- tracking hooks
# upstream's REAL TensorboardLogger is driven with synthetic losses; only the trainer around it is a stand-in.


class FakeModel:
    def __init__(self):
        self.image_summaries: dict = {}


def make_logger(tmp_path, monkeypatch, batch_size=30, n_eff=60.0):
    import torch
    from seqdesign_pt import autoregressive_train, model_logging

    logs, saved = [], []
    monkeypatch.setattr("tm_track.log", lambda metrics, step=None, prefix="": logs.append((step, dict(metrics))))
    monkeypatch.setattr(
        "tm_track.save_checkpoint",
        lambda step, metrics, save_fn, sidecar=None, sidecar_name="": saved.append((step, dict(metrics), save_fn)),
    )
    tracker = train.Tracker(batch_size=batch_size, sidecar={"tool": "t"})
    # restore the unpatched methods afterwards
    for cls, name in (
        (model_logging.TensorboardLogger, "log_loss"),
        (model_logging.TensorboardLogger, "log"),
        (autoregressive_train.AutoregressiveTrainer, "save_state"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    train.install_hooks(tracker, model_logging.TensorboardLogger, autoregressive_train.AutoregressiveTrainer)

    trainer = SimpleNamespace(
        model=FakeModel(), loader=SimpleNamespace(dataset=SimpleNamespace(n_eff=n_eff)),
        params={"snapshot_path": str(tmp_path / "sess"), "snapshot_name": "run"},
    )
    logger = model_logging.TensorboardLogger(
        log_interval=500, validation_interval=None, generate_interval=None, log_dir=str(tmp_path / "tb"), print_output=False
    )
    logger.trainer = trainer

    def step(n, bitperchar):
        trainer.model.step = n
        losses = {
            "loss": torch.tensor(2.0 * bitperchar), "ce_loss": torch.tensor(bitperchar),
            "bitperchar": torch.tensor(bitperchar), "weight_cost": torch.tensor(0.0),
        }
        logger.log(n, losses, 1.0)

    def snapshot(n):
        """What AutoregressiveTrainer.save_state does at step n, then the step's own logger call."""
        trainer.model.step = n
        path = tmp_path / "sess" / "run" / f"run.ckpt-{n}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
        tracker.on_snapshot(n, path)

    return tracker, logger, step, snapshot, logs, saved


def test_a_snapshot_on_a_loss_line_is_checkpointed_with_that_line(tmp_path, monkeypatch):
    _, _, step, snapshot, logs, saved = make_logger(tmp_path, monkeypatch)
    for n in range(1, 1001):
        if n == 1000:
            snapshot(n)  # upstream saves BEFORE it logs the step
        step(n, bitperchar=3.0 - n / 1000)
    stepped = [s for s, _ in logs]
    assert stepped[:9] == list(range(1, 10))  # the first nine steps print a line each
    assert 500 in stepped and 1000 in stepped
    assert [s for s, *_ in saved] == [1000]
    _, metrics, _ = saved[0]
    # the window ending at 1000 is steps 501..1000: mean of (3 - n/1000)
    assert metrics["train/bitperchar"] == pytest.approx(sum(3.0 - n / 1000 for n in range(501, 1001)) / 500, rel=1e-5)
    assert metrics["train/loss"] == pytest.approx(2 * metrics["train/bitperchar"], rel=1e-5)
    assert metrics["epoch"] == pytest.approx(1000 * 30 / 60.0)
    # the metrics the checkpoint carries are the ones logged at its step
    assert logs[-1][0] == 1000 and logs[-1][1]["train/bitperchar"] == metrics["train/bitperchar"]


def test_a_snapshot_between_loss_lines_uses_the_partial_window_and_logs_it(tmp_path, monkeypatch):
    _, _, step, snapshot, logs, saved = make_logger(tmp_path, monkeypatch)
    for n in range(1, 751):
        if n == 750:
            snapshot(n)
        step(n, bitperchar=2.0)
    assert [s for s, *_ in saved] == [750]
    assert saved[0][1]["train/bitperchar"] == pytest.approx(2.0)
    assert (750, saved[0][1]) in [(s, m) for s, m in logs]  # logged at the checkpoint's step too


def test_only_improving_snapshots_are_recorded_and_the_untrained_model_never(tmp_path, monkeypatch):
    _, _, step, snapshot, _, saved = make_logger(tmp_path, monkeypatch)
    snapshot(0)  # the untrained model upstream saves before training
    for n in range(1, 1501):
        if n in (500, 1000, 1500):
            snapshot(n)
        step(n, bitperchar=2.0 if n <= 500 else 1.5 if n <= 1000 else 2.5)  # the window ending at 1500 is the worst
    assert [s for s, *_ in saved] == [500, 1000]


def test_finish_refuses_a_run_without_a_snapshot():
    tracker = train.Tracker(batch_size=1, sidecar={})
    with pytest.raises(RuntimeError, match="no model"):
        tracker.finish()


def test_the_checkpoint_directory_holds_the_snapshot_and_the_log(tmp_path, monkeypatch):
    _, _, step, snapshot, _, saved = make_logger(tmp_path, monkeypatch)
    (tmp_path / "sess" / "run").mkdir(parents=True)
    (tmp_path / "sess" / "run" / "log.txt").write_text("the log")
    for n in range(1, 501):
        if n == 500:
            snapshot(n)
        step(n, 1.0)
    out = tmp_path / "ckpt"
    out.mkdir()
    saved[0][2](out)
    assert (out / train.MODEL_FILE).read_bytes() == b"weights"
    assert (out / "training_log.txt").read_text() == "the log"
