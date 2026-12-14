# Carnatic music generation and recognition

**[Raga classifier and listening benchmark](classifier/README.md)** · [Agent protocol](classifier/PROTOCOL.md) · [Manodharma guide](classifier/MANODHARMA.md) · [40 raga cards](classifier/CARDS.md)

## Raga recognition from audio

The frozen [40-raga listener](classifier/STUDY.md) identified **383 of 493 archival recordings (77.7%)** from the first 90 seconds without supplied pitch or tonic. The answer was among its top three on 436. The [partial benchmark](classifier/combined/RESULTS.md) includes 53 credited leads and all 40 ragas. Only two reached 25 examples. The [protocol](classifier/BLIND.md) explains selection, duplicate checks and the missing 507 recordings. The earlier 92.3% figure measures development performance with published pitch and tonic.

The [controlled experiments](classifier/CONTROLLED.md) compare tonic estimation, melody tracking, spectral evidence and longer phrase context. They include an experimental command for [ranking user-defined labels](classifier/CONTROLLED.md#use-the-experimental-encoder) from a few examples per label.

## Bēgaḍā · three violin ālāpanas

Each performance lasts 30 seconds. A single synthesized violin plays over a quiet four-string drone, without percussion or a fixed beat. Sa is E4 (329.63 Hz).

| Take | Listen for | Symbolic score |
| --- | --- | --- |
| **[55 · first choice](renders/begada-55.wav)** | A long Ma between Pa and Ga, a quick answer at 3.5 s, then a high Sa that opens into the upper register. | [JSON](renders/begada-55.json) |
| [44](renders/begada-44.wav) | A Sa–Ga–Ri–Ga opening, a low-register answer, and the longest final Sa. | [JSON](renders/begada-44.json) |
| [108](renders/begada-108.wav) | The early dip below Sa, a long middle-register run, and a second visit to the low strings just before the close. | [JSON](renders/begada-108.json) |

All three files are stereo 48 kHz, 16-bit PCM WAVs. The violin and drone are original digital synthesis. The design aims for the contrast between a sustained bow and very fast left-hand turns. The bow changes still have a more regular character than a live player's.

## Render a new take

From the repository root, using Python 3.10 or newer, install NumPy and SciPy once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'numpy>=1.26' 'scipy>=1.12'
```

The following commands work offline. Each integer seed writes a WAV and a JSON score. The separate output directory keeps the published takes intact.

```sh
PYTHONPATH=src .venv/bin/python -m begada --seed 314 --out /tmp/my-begada
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

For a repeat of the release, use seeds 55, 44 and 108. The build used CPython 3.15.3, NumPy 2.5.5 and SciPy 1.18.1 on Apple silicon. Floating point results may vary across systems. No samples, external impulses, trained weights, MIDI, audio analysis or network service are needed to render.

## Reading the music

[The grammar](src/begada/score.py) chooses a six-phrase plan, short movements within each phrase and optional extensions. Every choice precedes synthesis. Changing the seed changes the swaras, durations, ornaments and bowing. The final cadence lands on Sa. Pa and Sa have comparatively little incidental vibrato.

- `S R G M P D N` denote middle-register swaras. `p d n` are below them and `s r g` above.
- In the source, `'` means a quick touch, an unmarked swara gets ordinary length, and `-`, `~`, `:` and `_` give successively more time. The tilde also requests an ornament. A slash divides bow groups. The score is timed in seconds.
- Each JSON phrase contains bows. Each bow has an energy and a list of notes. Each note records its absolute start, swara, gamaka and `knots_s_cents`. A knot is a pair of elapsed seconds **within that note** and cents above Sa. The last knot gives the note duration. For example, the first Ma in take 55 starts at 0.80243 s, descends from 702 cents to 510.36 cents in 75.7 ms, lingers, then rocks between Ga and Pa.
- The renderer interpolates the knots with a shape-preserving cubic. Small finger fluctuations, rosin noise and the room come from separate seeded processes. To replay a decoded score directly, call `begada.sound.render(score)`.

The Ma and Ni gestures depend on their approach and length. A sustained descending Ma can pause a little above ordinary Ma before a rebound. Ni can reach toward upper Sa and fall toward Dha. These choices draw on [Musical Concepts II, §11.4](https://spmvv.ac.in/ddefiles/ugcproposals/2025/05/MAMUD2_2_Musical_Concepts_II.pdf#page=135). They represent one interpretation. The timing separates quick movements from sustained tones, inspired by [Viraraghavan et al. on Carnatic transients](https://arxiv.org/abs/1711.02318).

## Sound and listening

[The synthesizer](src/begada/sound.py) models the bridge drive with a rounded sawtooth and phase-shifted returns. Bow pressure controls the harmonic roll-off. Short noisy attacks mark bow reversals. A bank of damped resonances models the wooden body, bridge region and open strings. See [Woodhouse on the bridge hill](https://euphonics.org/wp-content/uploads/2022/03/BridgeHill.pdf) for the acoustic idea. Plucked harmonic sums with slowly beating partials form the drone. Synthesized early reflections and a diffuse stereo decay place both instruments in the same space.

I compared successive renders by ear for register balance, bow articulation, the pacing of the turns and where a phrase comes to rest. The early versions had too much sustained nasal tone and mechanically even bends. Later passes separated bend timing from note length, added pressure changes within a bow, varied the time between replies and softened the drone. I chose 55 for its unhurried opening and the contrast with its quick return from high Sa.

## Originality check

The [listening sources](audit/sources.json) stayed outside the checkout. Only the independent [audit](audit/README.md) analyzed recorded pitch, after the three performances were frozen. The audit has no connection to the render path. See the [report](audit/REPORT.md) for the comparisons, control tests, offline rebuild and limits of the screen. Short idiomatic movements can recur across performances of the raga.
