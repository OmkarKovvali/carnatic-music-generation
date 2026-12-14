# Independent listening-source audit

This is a separate evaluation program. Run it only after the renders have been frozen. It reads the finished WAVs and the research recordings via FFmpeg. All pitch arrays stay in the audit process and are discarded on exit. The synthesizer has no use for them.

With NumPy, SciPy and FFmpeg installed, run the synthetic controls alone with `python audit/check.py`, or include the recordings in a directory outside the checkout.

```sh
python audit/check.py --renders renders/*.wav --references /path/to/research/*.mp3
```

## What counts as a match

- Decode at 8 kHz mono. Estimate the predominant pitch every 25 ms using peaks of the normalized autocorrelation in 50 ms frames. Reject weak periodicity and median-filter isolated errors over three frames.
- Advance a six-second render window by 250 ms. Compare against **every** 25 ms reference position at nine reference lengths from 90% to 110% of that duration. Six seconds aims to capture a sustained phrase beyond a single short ornament.
- Require reliable pitch in both recordings for at least 75% of the window and a standard deviation of at least 1.2 semitones on each overlapping track. This suppresses matches to unpitched sections and steady drones.
- Subtract the mean pitch on the overlapping frames from each curve to allow arbitrary constant transposition. Flag a pair if its Pearson correlation is at least 0.94 **and** its centered root mean square error is at most 0.55 semitones. The two limits seek close agreement in shape and actual interval sizes, allowing roughly a quarter tone of error. They are screening heuristics fixed before inspecting any reference results.
- The reported best pair minimizes the larger of `(1 − correlation) / 0.06` and `RMSE / 0.55` among eligible comparisons. A value of one or less triggers review. Missing eligible windows also fail the check. Overlapping comparisons are highly dependent.

The positive control embeds a synthesized random glide 3.75 semitones higher and 6% longer in silence with added noise. Its time-reversed query serves as a negative control. The test checks detection and approximate localization. These controls do not measure sensitivity on old concert recordings.

A flag warrants listening and source inspection. A clean result cannot prove authorship. Competing voices, accompaniment, pitch-tracker errors, smaller fragments, substantial timing changes and unvoiced passages can all conceal a match.
