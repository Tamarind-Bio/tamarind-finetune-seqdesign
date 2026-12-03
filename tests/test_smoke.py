"""CPU smoke: the REAL training path (train.py -> vendored upstream run_autoregressive_fr), then the REAL predictor entry
(python train.py under TAMARIND_MODE=predict), then the conformance checker.

Nothing is stubbed except the size of the run: 40 iterations at batch size 4 instead of 25,000 at 30, set through the run's
hyperparameters file (which, unlike an environment override, is not range-checked, so it can go below the form's minimum of
1,000). The model is upstream's real 1.3M-parameter network, trained from scratch as in production. The subprocess runs with a
PATH that has no `git`, like the image, to prove upstream's gitpython import survives that.
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, family_records, write_fasta

ITERATIONS, SNAPSHOT, BATCH = 40, 20, 4


def base_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PATH",)}
    env.update(
        {
            "PATH": str(Path(sys.executable).parent),  # no git on it
            "GIT_PYTHON_REFRESH": "quiet",  # the Dockerfile sets this
            "CUDA_VISIBLE_DEVICES": "",
            "TAMARIND_RUN_DIR": str(tmp_path / "run"),
        }
    )
    return env


@pytest.fixture(scope="module")
def trained(family_fasta, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("train")
    hp = tmp / "hp.json"
    hp.write_text(json.dumps({"numIterations": ITERATIONS, "snapshotInterval": SNAPSHOT, "dropoutP": 0.5, "batchSize": BATCH}))
    env = base_env(tmp)
    env.update(
        {
            "TAMARIND_HYPERPARAMETERS": str(hp),
            "SEQDESIGN_WORK_DIR": str(tmp / "work"),
            "fastaFile": str(family_fasta),
        }
    )
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return tmp / "run", done


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_training_run_reports_what_the_platform_reads(trained):
    run_dir, _ = trained
    out = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(run_dir),
            "--objective", "train/bitperchar:min",
            "--require-file", "seqdesign_model.pth", "--require-file", "tamarind_sidecar.json",
            "--source", "train.py", "predictor.py",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr


def test_losses_are_logged_where_upstream_prints_them_and_the_best_snapshot_wins(trained):
    run_dir, done = trained
    metrics = records(run_dir / "metrics.jsonl")
    stepped: dict[int, dict] = {}
    for m in metrics:  # log_final adds a second line at the best step; merge the lines of one step
        if m.get("step") is not None:
            stepped.setdefault(m["step"], {}).update(m)
    # upstream prints a loss line for steps 1-9; a snapshot at 20 and 40 adds the partial window
    assert sorted(stepped) == [*range(1, 10), 20, 40]
    for line_step in (1, 9, 40):
        m = stepped[line_step]
        assert {"train/loss", "train/ce_loss", "train/bitperchar", "epoch"} <= set(m)
    # upstream's own printed window at step 1 is the same number we logged
    printed = [line for line in done.stdout.splitlines() if "loss, ce_loss, bitperchar at step        1:" in line]
    assert len(printed) == 1
    assert float(printed[0].split(":")[-1].split(",")[-1]) == pytest.approx(stepped[1]["train/bitperchar"], rel=1e-5)
    # both snapshots were recorded; the registered one is the lowest training bitperchar (here the later one)
    ckpts = records(run_dir / "checkpoints.jsonl")
    assert [c["step"] for c in ckpts] == [20, 40]
    assert ckpts[1]["metrics"]["train/bitperchar"] < ckpts[0]["metrics"]["train/bitperchar"]
    assert any(m.get("final/best_step") == 40.0 for m in metrics if m.get("step") is None)
    assert "SeqDesign-PyTorch git hash:" in done.stdout


def registered_directory(run_dir: Path) -> Path:
    ckpts = records(run_dir / "checkpoints.jsonl")
    live = [c for c in ckpts if Path(c["path"]).is_dir()]
    return Path(min(live, key=lambda c: c["metrics"]["train/bitperchar"])["path"])


def predict(trained, tmp_path, query: Path):
    run_dir, _ = trained
    inputs_file = tmp_path / "inputs.json"
    inputs_file.write_text(json.dumps({"fastaFile": str(query)}))
    out = tmp_path / "predictions.csv"
    env = base_env(tmp_path)
    env.update(
        {
            "TAMARIND_MODE": "predict",  # what the platform sets: run.sh stays `python train.py`
            "TAMARIND_WEIGHTS_DIR": str(registered_directory(run_dir)),
            "TAMARIND_PREDICTOR": "predictor.py:SeqDesignPredictor",
            "TAMARIND_INPUTS_FILE": str(inputs_file),
            "TAMARIND_PREDICTIONS_FILE": str(out),
        }
    )
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False)
    return done, out


def test_predictor_scores_the_query_with_the_trained_model(trained, tmp_path):
    members = family_records(10)  # sequences the model was trained on
    rng = random.Random(3)
    scrambled = [(f"scrambled_{i}", "".join(rng.sample(seq, len(seq)))) for i, (_, seq) in enumerate(members)]
    # lowercase, gaps and a trailing stop are normalised before scoring, exactly as in the built-in tool
    messy = [("messy", members[0][1][:30].lower() + "-." + members[0][1][30:] + "*")]
    query = write_fasta(tmp_path / "query.fasta", [*members, *scrambled, *messy])
    done, out = predict(trained, tmp_path, query)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    check = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(trained[0]), "--objective", "train/bitperchar:min",
            "--predictions", str(out), "--columns", "name,sequence,bitperchar,mean,forward,reverse",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert check.returncode == 0, check.stdout + check.stderr
    rows = list(csv.DictReader(out.open()))
    assert [r["name"] for r in rows] == [n for n, _ in [*members, *scrambled, *messy]]
    score = {r["name"]: float(r["bitperchar"]) for r in rows}
    # the family scores better (lower) than the same residues in a random order
    assert sum(score[n] for n, _ in members) < sum(score[n] for n, _ in scrambled)
    # the messy copy was cleaned to the member it was made from, so it scores like it
    assert rows[-1]["sequence"] == members[0][1]
    assert score["messy"] == pytest.approx(score[members[0][0]], rel=1e-6)
    # mean is the summed cross-entropy: bitperchar x length is not it, but it grows with length and forward/reverse average to it
    for r in rows:
        assert float(r["mean"]) == pytest.approx((float(r["forward"]) + float(r["reverse"])) / 2, rel=1e-5)
    # deterministic: the wrapper's dropout recipe makes scoring repeatable
    again, out2 = predict(trained, tmp_path, query)
    assert again.returncode == 0
    assert out2.read_text() == out.read_text()


def test_predictor_refuses_a_query_upstream_would_silently_thin_out(trained, tmp_path):
    query = write_fasta(tmp_path / "bad.fasta", [("ok", "MKTLLV"), ("bad", "MKTXLV")])
    done, out = predict(trained, tmp_path, query)
    assert done.returncode != 0
    assert "20 standard amino acids" in done.stderr
    assert not out.exists()
