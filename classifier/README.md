# Carnatic raga recognition and listening benchmark

Start with the [current listener](STUDY.md), [493-recording results](combined/RESULTS.md), [duplicate audit and exclusions](BLIND.md) and [controlled experiments](CONTROLLED.md). Use `python -m ragalab.classify recording.wav --seconds 90` for the frozen 40-way listener. The experimental [few-shot tool](CONTROLLED.md#use-the-experimental-encoder) accepts a separate example library. The original baseline and listening study follow.

This repository includes a [trained model](raga40.npz), a [listening guide](MANODHARMA.md), [40 training-set profiles](CARDS.md), and a blind audio quiz generator. It ranks three of 40 Carnatic ragas from a recording. The best input is a sustained passage in one raga. It always chooses from the list, even for unrelated audio or a rāgamālika. A ranking is not a probability or an authenticity judgment.

## Results on unseen lead artists

| Input | First choice | Within three | Macro recall |
|---|---:|---:|---:|
| Saraga audio, 30 s, estimated Sa | 24/37 (64.9%) | 29/37 (78.4%) | 65.3% |
| Saraga audio, 30 s, annotated Sa | 24/37 (64.9%) | 29/37 (78.4%) | 66.3% |
| Saraga audio, first 90 s or less, estimated Sa | 31/37 (83.8%) | 33/37 (89.2%) | 87.5% |
| CMD, 30 s of published melody pitch and refined Sa | 59/82 (72.0%) | 73/82 (89.0%) | 73.8% |
| CMD, full pitch track and refined Sa | 79/82 (96.3%) | 80/82 (97.6%) | 96.3% |

Macro recall gives each represented raga equal weight. The 30 s audio task best reflects a short file handed to the CLI. The longer pass is a follow-up on the same frozen model and same audio test set. Two sources supplied 69.21 and 30.47 seconds. That pass also starts earlier, so it does not isolate the effect of duration. The full CMD result benefits from long context, previously extracted melody and recording-level tonic information.

The [CMD manifest](cmd.csv) has 480 recordings, 12 per raga. The three splits have 323, 75 and 82 recordings with 28, 18 and 17 normalized lead artists respectively. An integer program assigned entire artist groups while minimizing deviations from two validation and two test tracks per raga. The committed assignments are authoritative. All 40 classes occur in each split.

The [Saraga manifest](saraga.csv) uses the 90 recordings matching a single class ID in that vocabulary. There are 36 training clips across 19 ragas, 17 validation clips across 16 ragas and 37 test clips across 24 ragas. The classifier always considers all 40. Matching artists inherit their CMD assignment. Other artists are held out. Across the two datasets 37 MusicBrainz recording IDs coincide, 12 in test. No shared recording crosses a split. The 25 audio test items absent from CMD scored **14/25** first and **18/25** within three. Do not combine the datasets as independent trials.

Small samples matter. There are only nine lead artists in the audio test and only two audio test examples of Bēgaḍa, one recognized. Different renditions of the same composition, shared accompanists, and unrecognized aliases may cross splits. These are recording-level labels. An introduction, tuning, speech, percussion or a different raga in a short excerpt may conflict with its track label. The data include compositions as well as improvisation. No ālāpana-only accuracy is established.

See [validation ablations](validation.json), [validation results](validation-scores.json), [test results](test-scores.json), [extended audio](extended-test.json), [per-raga counts](per-raga.json) and [listening results](listening-scores.json). Commit `6343c5d` froze the weights and pilot responses before test scoring.

## Predict from a file

Use a checkout of this repository, Python 3.12 and FFmpeg. Run from the repository root. The classifier environment is separate from the synthesizer.

```sh
uv venv -p 3.12 .raga/env
uv pip install --python .raga/env/bin/python -r classifier/requirements.txt
source .raga/env/bin/activate
export PYTHONPATH=src
python -m ragalab predict renders/begada-55.wav
python -m ragalab predict renders/begada-55.wav --sa 329.627557
```

The first command after setup estimates Sa. The second supplies it in Hz. Use `--seconds 90` to change the default 180 s cap. The model folds octaves, so automatic Sa is displayed between 110 and 220 Hz. The voiced fraction is the fraction of frames assigned a melody pitch. Very short or silent inputs can fail. A long mixed-raga concert should be cut into single-raga passages first.

The previously synthesized seeds 55 and 44 ranked Bēgaḍa first. Seed 108 ranked Behāg, Dhanyāsi and Kāṁbhōji. These were informal probes after training. None of the synthetic performances contributed to the data. The model is trained on concert repertoire and cannot certify a generated violin performance.

## Run a fair agent comparison

See [protocol](PROTOCOL.md). The 40-choice pilot compared eight 30 s items. I answered 1/8 first and 2/8 within three by ear. The classifier scored 5/8 and 6/8 on the same items. In a six-choice exercise I heard six labeled examples before classifying 13 items. I scored 5/13 and 9/13. The classifier restricted to those same six options scored 11/13 and 11/13. Three clips recurred from the pilot. The choice sets, material and prior exposure differ. This is exploratory evidence from a working session, not a controlled measurement of a specific GPT release.

## Representation and training

1. The audio path decodes mono at 22,050 Hz. Essentia estimates Sa and tracks the predominant melody with a 196-sample hop, about 8.89 ms. The CMD path uses every second published pitch sample to match this rate. We take a 30 s excerpt starting 25 s in, or center it for recordings shorter than 80 s on CMD. The Saraga decoder reads up to 65 s, so its excerpt starts at 17.5 s or earlier. The same WAVs feed human and classifier listening tests.
2. Express pitch as 1,200 times the base-two logarithm of frequency divided by Sa. Mask unvoiced frames. A 5-cent histogram and a low-motion-weighted version capture intonation and dwell. The grid spacing is finer than the tracker's effective precision. We do not force singers onto 22 fixed pitches.
3. Estimate velocity and acceleration before octave folding. Count pitch pairs at 80, 230, 520, 1,050 and 2,200 ms. Add coarse three-point movements and distributions over incoming and outgoing slopes around a pitch. These capture local phrase order. They cannot explicitly represent a full ālāpana, lyric alignment, tāḷa phase or separate violin and vocal lines.
4. Smooth each distribution, take its square root and train a regularized linear classifier over the combined 10,800 values. A full track and one short excerpt per training recording yield 644 rows after excluding two insufficiently voiced excerpts. A second ridge model trained on 36 Saraga training clips compares persistent energy near harmonics of three possible tonic centers. The predicted raga and tonic use joint evidence. The initial detector found Sa within 50 cents modulo octaves on 28/37 raw test clips. The final system got 30/37.
5. We used validation to compare feature families, regularization, extra training crops, shifted-tonic negatives and tonic selection strategies. On 75 short CMD validation excerpts, pitch alone recognized 25, adding dwell gave 31, motion gave 40, and multiscale pairs and triples gave 63. Explicit incoming and outgoing motion retained 63 and improved annotated-Sa validation audio from 12 to 13 out of 17. The experiments do not establish a unique optimal architecture.

## Rebuild from source data

See [sources and terms](SOURCES.md). The frozen model works without the datasets. For rebuilding, obtain the [open feature archive](https://zenodo.org/records/7278506), then run the following after setup. This uses the local CMD archive and fetches only Saraga audio prefixes. Alternatively pass `--saraga-zip /path/to/saraga1.5_carnatic.zip` in place of `--fetch-clips`.

```sh
python -m ragalab prepare --cmd-zip "/path/to/Indian Art Music Raga Recognition Dataset (features).zip" --fetch-clips
python -m ragalab train
python -m ragalab evaluate validation
python -m ragalab.cards
python -m ragalab evaluate test
python -m ragalab.longer
python -m unittest discover -s tests -v
```

Preparation caches derived inputs under `.raga/`. Training rewrites the model and validation files. Evaluation writes reports. For a new model comparison, use validation while developing and reserve a fresh holdout for confirmation. Model input has no artist name, title, file path, lyrics or ground-truth raga field.
