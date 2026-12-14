# Second recognition study

The 37 Saraga 1.5 test items and 82 CMD test items have published results. Use them only for regression. Performance on those items will never decide what ships. Keep the older recognizer for paired comparisons.

## Primary test

Use all matched single-raga concert mixes from [Saraga Audiovisual, record 15102483](https://zenodo.org/records/15102483). Predict from the first 90 seconds or the entire piece if shorter. Score forced first choice across all 40 labels. No supplied Sa, stem, artist, title, filename, alternate answer, or rejection credit. Also report the first 30 and 180 seconds, within-three, macro recall, reliability, a paired comparison and uncertainty by resampling lead artists. Score an adaptive listening policy separately. Count failures as misses. Retain all matched files including intros. This is a different population from the earlier study.

Use the source's raga spelling map in the manifest. Distinguish Kannada from Kaanada, Karnataka Devagandhari from Devagandhari, and Shubapantuvarali from Pantuvarali. Check artist separation and unique mixes. Freeze the model and policy before evaluating this collection. A first-choice point estimate above 85% is the minimum improvement sought. Aim for 95%. Report if uncertainty straddles the threshold.

## Search

1. Develop on the original train and validation groups only. Sample more positions from each recording. A window inherits its recording's split. Compare regularized classifiers, training durations, and transformations of the trajectory histograms. Weight recordings equally in validation. Discard weak branches before tuning the survivors.
2. Stress the survivors with synthetic detuning, local pitch errors, interruptions and speed changes. Check real validation mixes separately for tracking and tonic errors. Compare tonal evidence and tonic alternatives. Keep the default method for each stage as a control.
3. Estimate confidence from development data. Lock the method for spending more listening time on uncertain cases. Preserve the full search ledger. Never train on a test artist. Keep waveform data and per-recording features out of Git and outside the independent synthesizer.
