# Independent audit of the frozen renders

**Result — no evidence of traced audio or extended melodic copying in the checks performed.** Six of six files rebuilt byte-for-byte. All 12 render–reference pairs had eligible windows. None triggered the predeclared review rule.

## Source and symbolic review

I inspected the complete generator under `src/begada/`, its package configuration and all three JSON traces. The CLI takes only a seed and an output directory. Its audio I/O consists of writing a WAV. I found no reference reader, external sound assets, imported pitch paths, event dumps, lookup of a performance by seed or calls into the audit code.

The score contains 64 short symbolic figures in 16 categories, at most 11 notes each, and seven possible six-phrase plans. It recombines figures and varies their timing, breaks, bow energy, approaches and gamaka control points. The synthesizer interpolates those points and builds excitation, bow noise, body modes, drone and reflections numerically. The fixed figures are visible in the code. I found no full-performance transcription.

| Seed | First gesture | Phrases | Bows | Swaras | Begada Ma / Ni gestures |
| ---: | --- | ---: | ---: | ---: | ---: |
| 55 | call | 6 | 13 | 60 | 6 / 2 |
| 44 | invocation answer | 6 | 15 | 59 | 4 / 3 |
| 108 | root lift | 6 | 14 | 64 | 5 / 5 |

The swara sequences and plans differ. I checked ordered knot times, pitch continuity inside each phrase, alignment between durations and event times, and nonoverlap between phrases. Each WAV contains 1,440,000 stereo frames at 48 kHz, 16-bit PCM, exactly 30 seconds.

## Offline verification

I copied just the four Python sources into an empty temporary directory, without caches, renders, traces, analysis code or reference files. I ran a fresh process per seed with a minimal environment and an existing installation of Python 3.15.3, NumPy 2.5.5 and SciPy 1.18.1 on macOS arm64.

```sh
PYTHONPATH=src python -B -s -m begada --seed 55 --out new
PYTHONPATH=src python -B -s -m begada --seed 44 --out new
PYTHONPATH=src python -B -s -m begada --seed 108 --out new
```

Each process ran under `sandbox-exec` with all networking denied and file data reads denied for the original checkout and the research directory, except the installed Python environment. I verified the policy with denied test reads in both directories and a denied loopback connection. I compared each new WAV and JSON as raw bytes against the corresponding frozen file. All matched. This establishes reproducibility on the tested stack. Floating-point results can differ on other systems.

## Independent sliding-window check

I fixed [the checker](check.py) and [its criteria](README.md) using synthetic tests before reading any reference pitch. I ran it on finished audio after the generator and seeds were frozen, using FFmpeg 8.1.1 for decoding. No reference-derived pitch series were saved or made available to synthesis.

```sh
python audit/check.py --renders renders/begada-{55,44,108}.wav \
  --references "$STUDY"/scout/*.mp3 "$STUDY"/ssi.mp3
```

Six-second render windows advance by 250 ms. Reference positions advance by 25 ms, with nine duration ratios from 0.90 to 1.10. The comparison removes constant transposition. Eligibility requires at least 75% jointly pitched frames and at least 1.2 semitones of standard deviation in each overlapping series. A flag requires both correlation ≥ 0.94 and centered RMSE ≤ 0.55 semitones. The transposed, stretched synthetic control was detected at **0.9982** correlation and **0.229** semitones RMSE. The time-reversed control did not flag.

The table shows the joint best pair for each scan under the [documented ranking rule](README.md), with both metrics from that same pair. In total 246,487,381 of 476,136,819 overlapping comparisons met the eligibility requirements. These are dependent windows.

| Source | Seed | Eligible / examined | Correlation | RMSE in semitones | Flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ganesh–Kumaresh | 55 | 4,410,747 / 16,414,146 | 0.8651 | 1.649 | 0 |
| Ganesh–Kumaresh | 44 | 4,128,084 / 16,414,146 | 0.7800 | 3.070 | 0 |
| Ganesh–Kumaresh | 108 | 4,130,226 / 16,414,146 | 0.7802 | 1.727 | 0 |
| Alathur Brothers | 55 | 33,757,943 / 54,045,684 | 0.9199 | 1.844 | 0 |
| Alathur Brothers | 44 | 32,120,735 / 54,045,684 | 0.7140 | 2.288 | 0 |
| Alathur Brothers | 108 | 31,973,007 / 54,045,684 | 0.8370 | 1.847 | 0 |
| Voleti | 55 | 45,429,256 / 85,088,691 | 0.7733 | 1.983 | 0 |
| Voleti | 44 | 41,711,846 / 85,088,691 | 0.6870 | 2.877 | 0 |
| Voleti | 108 | 41,619,537 / 85,088,691 | 0.8380 | 1.869 | 0 |
| Semmangudi excerpt | 55 | 2,477,375 / 3,163,752 | 0.7804 | 2.985 | 0 |
| Semmangudi excerpt | 44 | 2,367,300 / 3,163,752 | 0.6539 | 4.018 | 0 |
| Semmangudi excerpt | 108 | 2,361,325 / 3,163,752 | 0.8301 | 2.747 | 0 |

I also listened to the best-scoring pairs for seed 55 against Ganesh–Kumaresh and the Alathur Brothers. Broad rises and falls recur, but I heard different grouping, turn timing and lengths of held notes. I heard no sustained note-for-note match in those checks.

The four files yielded 476.03, 1,553.68, 2,442.66 and 96.58 seconds respectively, in table order. The fourth was the supplied 950,001-byte excerpt only. FFmpeg reported an incomplete packet. I verified 772,606 decoded mono samples at 8 kHz and scanned all available audio, with no extrapolation to the rest of that concert.

**Limits.** A clean screen cannot prove authorship or establish the historical origin of every short figure. Tracking can follow accompaniment or miss fast and overlapping material. The test can miss short fragments, low-motion passages, large timing changes and regions excluded by its reliability criteria. It does not estimate the likelihood of originality or assess artistic quality.

## SHA-256 manifest

```text
91357521e95c521c167c4d38f3681cb00955d7e276887647bd74c72265073ad7  audit/check.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  src/begada/__init__.py
6b6f88c189f5a61ff16f6fcf11dd2a77e0940a364cc63b2785a40203af9d350e  src/begada/__main__.py
30e29b65818de7fb9f8dbb89d3cc137a9baaecaef27206274fcdcea220cb8c8a  src/begada/score.py
f3123bcb2cf6325f3a7eb88a60f51c521717cbe9d143159eef0ef64b8c54d8fd  src/begada/sound.py
2191aecf881c367743fd540e4e2d7e51758fc5a9d1a43a14d6ef9bdc570a6794  renders/begada-55.wav
d64c9929a276e3a208649364cb1865135c8c797f00a6947029b64ba6aefaed65  renders/begada-55.json
4bdc25262c0c9147cd9141273722d02f4284147225f39dfb475686dbde99e72f  renders/begada-44.wav
981a3209098b1a9f222197e83ba50e65db69894d705eb5418bfef3fc324b7e86  renders/begada-44.json
dc61e9d99361c9bd772ab8e08328cdee96714a0f791f127c9af3ec8311877a5e  renders/begada-108.wav
87eac398b75818a497656a27853dddb3135a93d31a5ec5371cfae1ae6bff58a7  renders/begada-108.json
afeeef4fb3e447d8b93fac77af3c66655bdaa68de19c7fb8600fc289ea27a93c  HariNarayanaBegada.mp3
d5c9da7c3c2beeb59bcf2546aa660f273f3997ff368d61361f0c5a6f07deaafd  alathur-brothers-calcutta.mp3
6fc0f026cb59cfacebce9c291f974c21c0aa665e938e87d9f6be5fa2e0c400c0  voleti-rukmini-dorai-concert.mp3
a6c873fcb18185f009bf8cb7c82d3b9b7b55c112bad243d2674d986e9ac178b3  ssi.mp3
```
