# Blind listening protocol

The objective is to rank the correct raga among 40 candidates from one anonymous audio excerpt. Record the exact model version, prompt, decoding settings, tools, study condition, split and quiz seed. No model API or credentials are needed to make or score a quiz.

## Prepare the rooms separately

From the repository root, after [environment setup](README.md), prepare audio once. Use the same fixed files for all conditions.

```sh
python -m ragalab prepare --fetch-clips
python -m ragalab quiz .raga/dev-run --split validation --seed 93
python -m ragalab quiz .raga/test-run --split test --seed 942821
```

Each quiz creates three separate paths. Give the listener **only** the blind folder for an unaided run. In a new session with a separate workspace, provide the WAVs as actual audio and TASK.md as instructions. Never give the listener access to the original checkout, the parent folder, keys, manifests, previous chats or prediction files. A file name in a prompt alone does not present audio. The quiz directory is a convenience for the evaluator, not an access-control boundary.

| Condition | Materials given to a fresh listener |
| --- | --- |
| Unaided | `blind/` only. No search, classifiers or pitch tools. |
| Guided | Identical blind inputs plus [MANODHARMA.md](MANODHARMA.md) and [CARDS.md](CARDS.md). Do not follow links during testing. |
| In context | Same guide and blind inputs plus `examples/`, which contains WAVs and `labels.json` for 36 training items across 19 classes. Absence of an example never excludes a class. |
| Classifier | Run the local benchmark on the same files. It uses the fitted weights and audio only. |

For each condition, start a fresh context. If necessary, divide questions into fixed batches and repeat the same study materials before each batch. Give no answer feedback until all answers are frozen. Use validation for prompt design. Changing the seed only permutes a fixed set of recordings. It cannot produce fresh data. Never infer an in-context improvement by comparing different choice sets.

## Submit and score

A response is a JSON object containing every ID once, with three distinct integer choices in order. The first choice determines top-1. Any listed match determines top-3. The evaluator rejects missing, extra, duplicate and invalid entries.

```sh
python -m ragalab score .raga/test-run/key.json answers.json
python -m ragalab.benchmark .raga/test-run/blind > .raga/model.json
python -m ragalab score .raga/test-run/key.json .raga/model.json
```

To reproduce the native pilot, use seed 20261213 and score [the saved answers](native-pilot.json) with `--limit 8`. This option requires exactly the first eight IDs. The pilot took place in a session with corpus setup context. The files were shuffled and anonymous and the key was withheld, but the session was not a fresh model evaluation. Clips were presented as mono 12 kHz playback copies to the listener. The classifier used the original mono 22.05 kHz excerpts. The model version was not independently verified.

## Smaller exercise with labeled examples

```sh
python -m ragalab quiz .raga/six --lesson --seed 73591
python -m ragalab score .raga/six/key.json classifier/native-lesson.json --lesson
python -m ragalab.benchmark .raga/six/blind --lesson > .raga/six-model.json
python -m ragalab score .raga/six/key.json .raga/six-model.json --lesson
```

The lesson includes one train recording for each of Behāg, Bhairavi, Bēgaḍa, Harikāmbhōji, Kalyāṇi and Tōḍi. All 13 test recordings in those classes are included. The first-choice uniform guessing baseline is 1/6, compared with 1/40 in the larger task. The lesson uses the same recordings as a subset of the larger task. Use a new context for each.
