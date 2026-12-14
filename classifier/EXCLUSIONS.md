# History for the next collection

The private export is a gzip-compressed JSON Lines file. Use it as an exclusion list before any future evaluation. It has no class answers, model predictions or scores. Names and file paths may still reveal labels, so keep this with the collection owner and away from query-time tools.

- `corpus`, `role`, `id` and `lead` identify each exposure. CMD and Saraga IDs are MusicBrainz recording IDs. Archive IDs use the first 16 hex characters of the archive SHA-1. AV IDs hash the original archive member name. Solo names may be short singer tags. For synthesis references the lead field preserves the original source credit string. Check aliases and members of ensembles separately.
- `use` records the historical training, selection or fusion-calibration role plus participation in grouped development. The original train and validation splits together were available to three-fold development. Embargo every split including all old tests and quizzes.
- `archive` and `member` identify source material where available. `sha1_file` refers to the full archive file. `sha256_cached_bytes` may cover only a source prefix, depending on the corpus. Compare identical byte ranges when checking that hash.
- `chromaprint_90s` contains the default compressed fingerprint from fpcalc 1.5.1 on the first 90 seconds or less. Decode the fingerprint before comparing aligned subwindows. Check arbitrary offsets, modified speeds, moved introductions and likely reissues. A missing fingerprint is never evidence of independence. The 37 CMD records with a matching Saraga MusicBrainz ID have a proxy fingerprint explicitly marked `saraga_same_mbid`. Other CMD source audio was unavailable.
- The screened short tracks are barred even though they were not scored. Four lecture IDs were conservatively included for teaching materials. The synthetic probes are generated audio. Neither the teaching entries nor the short rejects have acoustic fingerprints in this release.

To regenerate in a cloud checkout, first populate the existing benchmark caches with `python -m ragalab.intakes overlap`, then run `python -m ragalab.exclusions`. This writes .raga/exclusions.jsonl.gz. The external collection and its annotations have not been read or compared by this job. The next benchmark must still check for overlap against that collection before admitting any query.

## Export d7a9c63

Private object `s3://codex-storage-835175800403/datasets/carnatic/exclusions/d7a9c63/exclusions.jsonl.gz` contains 1,217 exposure rows, including 762 with a fingerprint. They are 725 audio sources plus 37 repeated proxies. There are 455 rows with no acoustic fingerprint, comprising 443 CMD IDs, eight short rejects and four lecture references. We verified the frozen ID set, uncompressed row counts, corpus and ID uniqueness, compressed file SHA-256, S3 content length and single-part ETag.

- Size 1,584,141 bytes
- SHA-256 `edc8cd71981e3a0e5a426d613b74c15aba2831594d85d91237981f60075e3006`
