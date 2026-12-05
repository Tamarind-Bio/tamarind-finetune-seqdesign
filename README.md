# SeqDesign Family Model Training

Train a [SeqDesign](https://github.com/aaronkollasch/seqdesign-pytorch) autoregressive model of one protein family on
Tamarind from a FASTA of related sequences: no alignment, no MSA and no structure. Watch the training loss live, compare
runs in Experiments, and score variants (substitutions, insertions, deletions) against the trained model. Open source;
fork it to change the training.

This is the Tamarind built-in `seqdesign-finetune` tool (and the model-serving half of `seqdesign-inference`, "SeqDesign
Variant Scoring") as a custom tool, with live tracking added. SeqDesign trains from scratch: there is no base model and no
pretrained weight.

## What it trains

Upload a FASTA of homologous sequences from a single protein family (at least 20; the published models used thousands). The
model is upstream's `AutoregressiveFR`: a forward and a reverse dilated-convolution network of about 1.3 million parameters.

**Input format** (`fastaFile`): standard FASTA. Lowercase letters, alignment gaps (`-`, `.`), whitespace inside a sequence and
a trailing `*` are handled for you. Anything outside the 20 standard amino acids (X, B, Z, U) is refused with the offending
records named, because upstream would otherwise drop those records silently. Text before the first `>` header (a first record
without its `>`, a comment line, a byte-order mark) is refused with its line number: the built-in tool dropped it together with that
record and trained on fewer sequences than were uploaded. The first header must not end in a number
(for example `>seq:12` or `>1234`): upstream reads that as a per-sequence sampling weight and would train on a reweighted set.

```
>homolog_00
MQIFVKELTGKTITLEVEPDDTIENVKAKIQDKEGIPPDQQRLIFAGKQLVDGRTLSDYNIQKESTLHLVLRLRGG
>homolog_01
MQIFVKTCTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKEDTLHLVLRLRHG
```

## Settings

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `fastaFile` | input (file, `.fasta`) | required | | The training sequences. |
| `numIterations` | hyperparameter (int) | 25000 | 1000 to 150000 | Training steps. See "Differences" for the maximum. |
| `snapshotInterval` | hyperparameter (int) | blank | 500 to 50000 | How often a snapshot is saved, in steps. Blank means `numIterations // 10`. Upstream also always saves at steps 1000, 2500, 5000, 10000, 25000, 50000, ... |
| `dropoutP` | hyperparameter (float) | 0.5 | 0 to 0.9 | Dropout probability. |
| `batchSize` | hyperparameter (int) | 30 | 1 to 100 | Sequences per step. Affects GPU memory and speed more than model quality. |

Fixed, as in the built-in tool: 48 channels, parameter-initialisation seed 11, protein alphabet, Adam (learning rate 0.001,
gradient clipping 100). Scoring uses the same 48 channels.

## What it reports

**No held-out validation: ranked on the training signal.** Upstream's `validate()` is a stub that returns zeros and is never
called, and a family model has no natural test split, so the only number is the loss on the batches it trains on. Runs are
ranked on `train/bitperchar` (lower is better). That number says how well the model fits the family it saw, not how well it
generalises; do not read it as validation quality.

Live (a point every 500 steps, and for each of the first nine steps, as upstream prints them):

| Series | Meaning |
|---|---|
| `train/bitperchar` | Cross-entropy per residue, **in nats** (natural log; upstream's name `bitperchar` is kept but it never divides by ln 2, so multiply by 1.4427 for bits), mean over the window since the previous point. **The objective (min).** |
| `train/loss` | The loss upstream minimises: `train/ce_loss` plus an L2 weight penalty scaled by the number of sequences, same window. |
| `train/ce_loss` | Cross-entropy summed over the residues of a sequence, averaged over the batch, same window. |
| `epoch` | `step x batchSize / sequences`: passes over the training set. |

Checkpoints: every snapshot upstream writes is recorded with the window that ends at its step, and the snapshot with the lowest
`train/bitperchar` is registered as the model (almost always the last one). A snapshot whose step falls between two loss points
(a `snapshotInterval` that is not a multiple of 500) is recorded with the mean over the steps since the last point. The model
directory holds `seqdesign_model.pth`, `training_log.txt` and the sidecar `tamarind_sidecar.json`. Final: `train/bitperchar` of the
registered snapshot, logged at its step. Datasets: the training sequences are recorded with `tm.log_dataset` (no validation set).

## Serving the model

`@tm.predictor` (`predictor.py`): scores query sequences against the model trained here. Models trained by this tool only; there
is no base-model mode to lose.

| Input | Meaning |
|---|---|
| `fastaFile` (`.fasta`) | Query sequences, with or without insertions and deletions. Cleaned like the training file (without the numeric-header rule). |

Output (`predictions.csv`), one row per query sequence: `name` (FASTA header), `sequence`, `bitperchar`, `mean`, `forward`, `reverse`.
`bitperchar` is the cross-entropy per residue, in nats (as in training), averaged over the forward and reverse models: the length-normalised score to rank
on (lower means the family model finds the sequence more plausible). `mean` is the cross-entropy averaged over the two models and
grows with length, so compare it only between sequences of equal length. Scoring is deterministic (dropout is off).

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **`numIterations` is capped at 150,000** (the built-in form allowed 250,000). The platform stops a run at 24 hours; the built-in
  tool measured 0.523 s per step on a T4 at batch size 30, so 250,000 steps is about 36 hours and 150,000 is about 22. A larger
  `batchSize` is slower per step and can hit the limit sooner (not measured). The default (25,000 steps, about 3.6 hours) is unchanged.
- **Memory 24Gi** (the built-in used 16Gi, which custom tools cannot declare). The GPU is a T4 (the built-in config also allowed an
  L40S); the timeout is 24 h.
- **The registered snapshot is the one with the lowest training bitperchar, not the newest.** The built-in tool copied the newest
  `.pth`. Here every snapshot is saved through `tm.checkpoint` and the best by `train/bitperchar` is registered (tracking requires a
  selection). The numbers are close, since the training loss falls steadily.
- `history.json` (the built-in loss-curve file) is not written: the live series above replace it. `training_log.txt` is kept.
- The image is built from upstream at a pinned commit; the built-in tool's image has no recipe we could read, so which upstream
  commit and `torch` version it carries is unknown. This repo uses `torch` 2.2.2 and the library versions in the Dockerfile.
- The predictor calls the vendored Python API instead of the `calc_logprobs_seqs_fr` console script, so it does not need the script's
  fixed `../sess/` directory layout. The steps are the same: load the `.pth`, dropout 0, minibatch 100, one pass.

## Upstream and licences

- Code: [aaronkollasch/seqdesign-pytorch](https://github.com/aaronkollasch/seqdesign-pytorch) at
  `f9391b2f4689827d7d2993d00830fbe2f406676a` (default branch `v3`, 2023-02-27), MIT, vendored unchanged in `vendor/seqdesign_pt/`
  (its `LICENSE` is kept there). Training reporting is added by wrapping three upstream methods from `train.py`.
- No weights: the model trains from scratch.
- `data_prep.py` is ported from Tamarind's `tamarind-utils` (the built-in tool's input preparation and wrapper rules).
- Citation: Shin, J.-E., Riesselman, A. J., Kollasch, A. W., et al. "Protein design and variant prediction using autoregressive
  generative models." Nature Communications 12, 2403 (2021). doi: 10.1038/s41467-021-22732-w

## Develop locally (CPU, no Docker)

The tests run the real `train.py` (upstream's trainer, 40 steps instead of 25,000) and the predictor on CPU. The family FASTA is
generated in code; no data file is committed.

```bash
uv run --python 3.11 \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --with pytest --with torch==2.2.2 --with numpy==1.26.4 --with scipy==1.13.1 --with scikit-learn==1.5.2 --with pandas==2.2.3 \
  --with biopython==1.84 --with pillow==10.4.0 --with gitpython==3.1.43 --with tensorboard==2.17.1 \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
