# Concert recognition study

The same frozen listener subsequently scored **383/493 (77.7%)** on [archival audio from 53 other leads](combined/RESULTS.md). Neither sample estimates a balanced 1,000-recording test. See the [development ablations](CONTROLLED.md) for later model comparisons.

The [plan](PLAN.md) defines the holdout and thresholds. The trained [listener](listener.npz) uses a temporal convolutional network and quadratic classifier. It ranks the same 40 labels as the [first study](README.md). The checkpoint contains classifier weights, with no audio or per-track pitch input needed at inference. The generator remains separate.

## Development record

| Experiment | 30 seconds | 90 seconds | Simulated errors |
|---|---:|---:|---:|
| Original training rows, linear model | 73.9% | 84.0% | 64.2% |
| Best radial basis model | 81.5% | 91.0% | 73.7% |
| Quadratic model after projection | 80.7% | 90.5% | 74.3% |
| Convolutional network, 40 outputs | 80.0% | 90.3% | 77.3% |
| Network with incorrect-tonic training | 81.6% | 91.0% | 77.1% |
| Quadratic and incorrect-tonic network | 83.6% | 92.3% | 77.7% |

These are **validation** figures with published CMD pitch and Sa. The 30 and 90 second columns average within recording, then across recordings. Excerpts from the same piece overlap. The new averages cover 596 short and 592 longer windows across 75 recordings. This differs from the earlier one-window validation. The 296 stress windows have artificial detuning, speed changes, interrupted pitch and drone substitutions. Training uses 323 recordings, with up to 5,470 clean rows plus 1,284 simulations. A simulation does not count as a new recording.

1. [Kernel search](search.json) compared 63 configurations. Centroids and the linear SVM trailed the nonlinear models. Mixed durations beat the original two rows per track. Increasing emphasis on pitch direction and turns helped. The radial basis model required support examples at inference.
2. [Projection](projection.json) and [quadratic expansion](quadratic.json) tested smaller representations. We expanded the kernel into linear weights and quadratic matrices so inference does not require support examples. [Dense networks](dense.json) on the same inputs did not improve the mean.
3. The [temporal network](temporal.json) reads locally quantized contours at 25 cents per bin plus a separate unvoiced token. The [joint network](joint.json) also trains on deliberately misaligned Sa. The extra output represents those shifts. It cannot identify arbitrary out-of-vocabulary music. The two runs have different training lengths and do not isolate the effect of this extra task.
4. [Fusion](fusion.json) fit nonnegative logit scales on validation by weighted cross entropy. The simulator received a quarter of the weight of a clean duration. The first network received zero weight alongside the joint network. Scores on this set are optimistic because it was used for both selection and calibration.
5. [Raw validation](raw-validation.json) uses the same 17 Saraga 1.5 recordings twice. The initial tonic estimate got 27 of 34 within 50 cents. A harmonic scorer trained on 36 training recordings proposes candidates on a 5-cent grid. Combining melody scores and acoustic evidence reached **14/17 at both durations**. This is 82.4%. The 90-second clips start earlier than the 30-second clips. The new concert test uses aligned starts.

## Run on cloud compute

Use Python 3.12 and FFmpeg, with the repository root as working directory. The inference environment needs only classifier/requirements.txt. Keep the source data, temporary files and model training on a remote machine.

```sh
export PYTHONPATH=src
python -m ragalab.classify /path/to/music.wav --seconds 90
python -m ragalab.classify /path/to/music.wav --adaptive
python -m ragalab.concert fetch
python -m ragalab.concert evaluate
```

Adaptive inference examines the first 30 seconds, extends to 90, then 180, and stops when the top estimate reaches 0.90 or the available audio runs out. Duration measures the musical context used, excluding processing time. All results are forced choices. Read high scores as estimates within a closed list. The 90-second setting is the primary test. The baseline always uses 90 seconds. Accuracy intervals use 10,000 resamples of lead artists. Calibration statistics exclude processing failures, which count as misses in accuracy.

For research install classifier/research.txt and follow the first study's data preparation. Training commands follow in order. Rebuilding on another accelerator can change results. Keep the published checkpoint for exact comparisons.

```sh
python -m ragalab.windows
python -m ragalab.search
python -m ragalab.project
python -m ragalab.quadratic
python -m ragalab.dense
python -m ragalab.temporal
python -m ragalab.temporal --joint
python -m ragalab.fusion
python -m ragalab.drone
python -m ragalab.export
python -m ragalab.tune
```

The export goes to .raga/listener.npz. The CLI reads the committed checkpoint under classifier/. Replacing it creates a new model version. A scored test is a regression suite for subsequent versions. It cannot confirm further changes as an untouched holdout.

## Cloud checks of the exported checkpoint

- [Same-recording replay](saraga-replay.json) and [hosted run](https://github.com/OmkarKovvali/carnatic-music-generation/actions/runs/49197638218). On the old 37 Saraga test recordings, the 30-second result rose from 24 to 26 correct, and within-three from 29 to 33. Macro recall fell from 65.3% to 61.1%. At 90 seconds, first choice rose from 31 to 34 (91.9%), within-three from 33 to 35 and macro recall from 87.5% to 89.6%. This test had been scored previously. Five alternative tracking or pooling settings and removal of the tonic penalty were compared on validation exclusively.
- [Solo singing](varnam-results.json) and [hosted run](https://github.com/OmkarKovvali/carnatic-music-generation/actions/runs/49197750011). The 40-way classifier got 18/23, 23/23 and 22/23 at 30, 90 and 180 seconds. Six in-vocabulary compositions are represented. Four of five out-of-vocabulary Abhogi clips received at least 90% confidence in a wrong class at 90 seconds. Treat confidence as conditional on the candidate set. A high value does not establish membership.
- The [new independent study](BLIND.md) excludes all of these recordings and artists.

## Independent Saraga Audiovisual test

[Protocol](PLAN.md) · [frozen run](https://github.com/OmkarKovvali/carnatic-music-generation/actions/runs/49197516396) · [metrics](av-results.json) · [predictions](av-predictions.json)

The primary first-90-second result was **97/107 (90.65%)**, with 102/107 within three. The previous model got 83/107 on these mixes. The new classifier corrected 15 misses and lost one previously correct item. The paired increase was 13.1 percentage points, with a 95% lead-artist bootstrap interval of +5.4 to +22.2 points. For accuracy itself the interval was 85.3–95.7%. The sample covers 35 credited leads and 35 of the 40 candidate ragas. Every item was decoded, including any opening material. No reference Sa or source separation was supplied. We independently recounted the saved ranked outputs and compared the checkpoint and roster hashes.

| Policy | Top one | Top three | Macro recall | Five-bin calibration error |
|---|---:|---:|---:|---:|
| First 30 s | 84 | 98 | 70.9% | 0.057 |
| First 90 s | 97 | 102 | 83.4% | 0.042 |
| First 180 s | 98 | 100 | 84.6% | 0.045 |
| Adaptive | 99 | 101 | 85.1% | 0.029 |

The adaptive policy used a mean 76.38 seconds. All 79 high-confidence first-90-second answers were correct in this sample. The Abhogi check above shows why this is unsafe to generalize outside the candidate vocabulary. All three Bēgaḍa recordings were classified correctly at 90 seconds. This sample cannot establish reliability for every class. The artist interval assumes leads are independent and does not cover distribution shift or uncertain metadata.

[Cloud replay](../.github/workflows/recognition.yml) is manual, read-only and outputs only report files. The original one-off workflows are preserved at their run revisions.
