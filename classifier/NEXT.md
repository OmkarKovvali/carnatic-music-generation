# Next independent evaluation

This is a prospective protocol. No audio or labels from the collection team's future blind pool were inspected here. Its independence from previous project recordings has not been established. Do not reuse the 493 performances to confirm subsequent model changes.

## Two separate questions

1. For the established 40 labels, keep the [originally frozen listener](BLIND.md) and first 90 seconds as the primary endpoint. Add aligned 30 seconds as a secondary measure. Report unknowns separately. Never collapse a new name into its nearest familiar raga.
2. For vocabulary expansion, lock the [support scorer](../src/ragalab/support.py) and [phrase encoder](phrase-encoder.npz) from revision d706a5c. It uses the initial estimated tonic, centered motion and phrase similarities at equal weight. Rank every label in the current task. Use three separately credited support performances where available, up to 180 seconds from each. The primary query is the first 90 seconds. Record the 30-second and single-example conditions separately using the same queries. Retain low-support classes in a separate report with their actual counts. Report both established and genuinely novel classes separately, then performance with all eligible labels competing. There is no target vocabulary cap.

The [development transfer study](CONTROLLED.md) had 20 candidates per episode, with published pitch and tonic in the support bank. The audio support tool estimates both. Its similarity values have no probability interpretation. A larger label list or raw support set may substantially change performance.

## Before anyone scores a query

- Have the collection owner compare canonical leads, recording IDs, archive members, file hashes and offset-tolerant audio fingerprints against the private exclusion manifest. Resolve aliases, excerpts, repeat uploads and shared performances before creating the roster. Do not infer independence from storage paths, source names or different file hashes alone.
- Keep artists and performances disjoint between query and support, including across ragas. Hold provisional or ambiguous labels out of the primary score. Track their counts and any independent adjudication. A raw query must never supply a label, tonic, pitch, file hint or composition to the listener.
- Pin the model, inference code, supported labels, support bank, query roster, audio hashes, ordering and label map before inference. Use one decision per recording. Keep decode and tracking failures as misses. Any subsequent change to the method needs an independent set.

Report top one, top three, macro F1, per-raga recall, false positives, confusion counts, failures, duration and compute time. Include 95% intervals from 10,000 whole-lead bootstrap draws with seed 953 and paired differences where rosters match. Keep unsupported labels and unverified items visible in the coverage table. Do not pool old tests into a fresh result.
