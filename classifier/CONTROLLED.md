# What limits short raga recognition?

The **40-class production decision stays with the frozen listener**. The larger temporal model improves development scores on supplied contours. It lost two answers on 30-second raw audio, and at 90 seconds it traded a gain for a loss. The acoustic and time-augmentation experiments also fall short of a convincing raw improvement. Do not use the 493-recording results to make this choice. The [blind protocol](BLIND.md) and its previously locked weights still govern that benchmark. No new model gets a fresh score on any previously evaluated performance.

## Development design

I used 398 CMD recordings (323 original train and 75 validation) and 53 from Saraga 1.5 (36 train and 17 validation). The 25 shared MusicBrainz IDs give 426 distinct IDs in total. These were existing project caches, staged on a separate Colab L4. I checked each Saraga prefix against its pinned SHA-256. The raw development recordings cover 27 of 40 ragas and just eight lead artists. The supplied-pitch corpus covers 40 ragas and 46 leads.

All methods use [three common folds](development-folds.json) grouped by normalized lead and recording. I chose assignments using counts, class coverage and overlap balance, before fitting. Every held-out artist is absent from that fold's fit in both corpora. The raw test counts by fold are 13, 14 and 26. CMD counts are 147, 95 and 156. Every fold trains on all 40 labels. Matching by ID and artist cannot detect unknown aliases. Different performances of a composition can cross folds.

This is **development cross-validation**. The production checkpoint cannot fairly predict folds containing its own training artists. I refit its architecture per fold, including projection, quadratic weights, the four-stage convolutional network with shifted-tonic negatives, and the harmonic tonic scorer. I kept the earlier hyperparameters and published fusion scales 8.13336 and 0.54115 fixed. Those scales and some design choices originated on the historical validation set now included here. This is not a nested independent estimate. The new fold-level fits use aligned prefixes, including for tonic training. The old study used a later 30-second window. The estimated-tonic results below use raw audio only.

Each test recording contributes one decision for each prefix, using the available audio if shorter. Macro F1 averages per-class F1 over labels represented in that sample. All 40 remain candidate answers. The 95% intervals resample entire lead artists 10,000 times. They describe this sample, with a particularly small number of independent raw lead groups. The [metrics](controlled.json) include support, nonzero confusion counts as true label, predicted label and count, paired wins and losses, intervals, five-bin calibration error and timings. [Predictions](development-predictions.json) store label index, score and tonic index for each branch. Label order is the sorted vocabulary from cmd.csv.

## Controlled comparison

| Input and model | 30 s correct | Macro F1 | 90 s correct | Macro F1 |
|---|---:|---:|---:|---:|
| Raw, initial Sa only | 32/53 | .583 | 39/53 | .750 |
| Raw, refit ensemble | 40/53 | .763 | 42/53 | .798 |
| Raw, annotated Sa | 39/53 | .772 | 43/53 | .850 |
| Raw, suppress persistent frequencies before tracking | 37/53 | .692 | 41/53 | .774 |
| Raw, longer-context network alone | 37/53 | .634 | 43/53 | .844 |
| Raw, quadratic plus longer network | 38/53 | .719 | 42/53 | .783 |
| Raw, harmonic spectrum alone | 26/53 | .501 | 26/53 | .490 |
| Raw, base plus harmonic spectrum | 40/53 | .761 | 42/53 | .798 |
| CMD pitch and Sa, refit ensemble | 306/398 | .774 | 372/398 | .935 |
| CMD pitch and Sa, quadratic plus longer network | 311/398 | .788 | 378/398 | .949 |

The raw base scored 75.5% (66.7–88.9%) and 79.2% (70.6–90.3%). Initial Sa was within 50 cents modulo the octave for 42 and 48 recordings. Joint scoring brought both to 49. Annotated Sa by itself is no guarantee of success. On raw 90-second audio the longer network plus quadratic branch had a paired change interval of −3.2 to +7.7 percentage points. On CMD at 90 seconds it gained nine and lost three, with an interval of −0.25 to +3.37 points.

### Isolating the tracker

On the same 25 shared performances at the same annotated Saraga tonic, replacing the automatic melody track with CMD's published melody changed 19 to 20 correct at 30 seconds and left 21 correct at 90. Substituting CMD's own fine tonic as well yielded 21 and 23. The automatic joint pipeline scored 20 and 22. The published track is a second estimate, with no guarantee of exact temporal registration across releases. These comparisons cannot attribute every remaining error to the raga classifier. See [matched controls](robustness.json) and [full measurements](controlled.json). A nine-view average over three speeds and three pitch offsets also left 40 and 42 correct. Averaging across tonic hypotheses with a probability mixture gave 39 and 42.

### Why these branches

- [Gulati et al.](https://sertansenturk.com/uploads/publications/gulati2016ragaRecognition_ismir.pdf) motivate lagged pitch relationships. [Sequential pitch distributions](https://arxiv.org/abs/2308.16421) and [DeepSRGM](https://arxiv.org/abs/2402.10168) motivated the experiment with longer temporal context. Two dilated convolutions at rates 2 and 4 extend the receptive field from about 1.6 to 11.9 seconds before pooling. Both networks use 4,800 updates, matched sample draws and shifted-tonic training. The larger network also has more parameters. We did not directly annotate gamakas or reproduce those papers' evaluations.
- The direct representation takes inspiration from [harmonic pitch-class profiles](https://essentia.upf.edu/reference/std_HPCP.html). It computes spectral contrast against a stationary background, sums five harmonics, folds soft salience by tonic and measures transitions at five delays. A kernel learns from analogous pitch representations on CMD because few raw training classes are available. This tests transfer from clean pitch to polyphonic spectra. It leaves open what a sufficiently large waveform-trained model could do.
- The 90-second raw median stage times were 556 ms decode, 3,429 ms tracking plus tonic evidence, 60 ms quadratic, 11 ms short convolution and 13 ms long convolution. The corresponding 30-second times were 271, 1,144, 53, 5 and 5 ms. Direct spectral features added about 786 and 262 ms respectively. These are wall times during a shared Colab run, including six concurrent front-end workers. Classifier stages used CPU. Training used the L4. Median component times are not an end-to-end latency guarantee. The raw timing arrays follow decode, tracking with tonic evidence, filtered tracking, spectrum, quadratic, short network, long network and spectral scoring.

## New labels with very little data

The [40-way support study](fewshot.json) tests prototypes with one or three full-length pitch examples per class. At 90 seconds, average one-shot accuracy was 38.9% with pitch histograms, 43.4% with lagged pairs, and 48.4% with pitch motion. Three examples gave 44.9%, 49.3% and 54.3% respectively.

For a harder transfer condition, split the classes into two disjoint groups of 20. Train the longer encoder for 2,400 steps on one group and classify the other group using only its labeled support examples. Swap groups, repeat in every artist fold and pool decisions. The queries always come from artists absent from both training and support. Twenty candidate labels are supplied in each episode. Raw acoustic tonic fitting also excludes the target half of the classes. I repeated each support draw 25 times with fixed seeds. Support uses distinct recordings and may include multiple recordings by the same support artist. The reported standard deviations describe variation in support choices, not independent trials. No result measures 100-way or 200-way recognition.

| Three examples per new label | 30 s motion | 30 s combined | 90 s motion | 90 s combined |
|---|---:|---:|---:|---:|
| [Published pitch and tonic](transfer.json) | 46.1% | 59.8% | 68.2% | 78.5% |
| [Raw audio, acoustic tonic](raw-transfer.json) | 45.6% | 65.7% | 60.6% | 65.7% |

Raw combined macro F1 rose from .397 to .571 at 30 seconds and from .565 to .603 at 90. The learned encoder alone reached 68.2% at 90 seconds with the initial tonic estimate. These are exploratory comparisons. A new untouched evaluation is required before choosing an extension for deployment.

## Use the experimental encoder

The [1.8 MB encoder](phrase-encoder.npz) is a separate fit with 4,800 steps on the original 323 CMD training recordings. Its classification head is removed. Its NumPy output matched PyTorch within 0.000002 on three contours. An audio smoke test verified the ranking path. The support experiments above use fold-specific models, full pitch support and different class splits. They do not measure this exported CLI.

Use the inference dependencies from [the study](STUDY.md). Supply a CSV with headers `raga,audio`, paths relative to that CSV and two or more distinct labels. Give each label several different recordings. The command uses the initial automatic tonic, up to 180 seconds per support item and a 30- or 90-second query. It averages centered cosine similarity for motion and the learned embedding. Its scores are similarities. It always ranks the list and has no calibrated unknown class.

```sh
export PYTHONPATH=src
python -m ragalab.support examples.csv query.wav --seconds 90
python -m ragalab.development --verify
```

## Reproduce on cloud compute

Use Python 3.12, FFmpeg and classifier/requirements.txt. For training add CUDA PyTorch 2.11.0 (cu128 in this run). The earlier research.txt describes a different environment. Keep the [source terms](SOURCES.md) and [CMD feature release](https://zenodo.org/records/7278506) with the project. Run in a fresh checkout, as these commands regenerate development reports. Fresh GPU fits can vary. The saved fold map, estimates and measured metrics are authoritative.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m ragalab.development --prepare /path/to/features.zip
python -m ragalab.front
python -m ragalab.controlled
python -m ragalab.ctrlfit
python -m ragalab.ctrlscore
python -m ragalab.measure
python -m ragalab.probe
python -m ragalab.fewshot
python -m ragalab.newclass
python -m ragalab.transfer
python -m ragalab.rawtransfer
python -m ragalab.development --verify
python -m ragalab.development --export
```

The export writes to .raga/controlled and leaves the committed encoder untouched.
