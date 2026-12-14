# Frozen raw audio results

[Protocol](BLIND.md) · [Accepted sources](blind.csv) · [Coverage CSV](blind-coverage.csv) · [Ranked answers](blind-ranks.csv) · [Scores](blind-predictions.json) · [Metrics](blind-results.json)

**242/311 correct (77.8%)** on the first 90 seconds. The top three included the credited label on 276/311 (88.7%). Processing failures count as misses (0). The 95% interval from 10,000 resamples of whole leads is 70.7% to 82.8%.

This partial benchmark covers 40/40 classes, 20 leads and 311/1,000 target recordings. The shortfall is 689. Ragas and performers contribute unequal numbers of items. Equal weighting by represented raga gives 77.7% recall. Equal weighting by lead gives 71.0% accuracy. Neither can substitute for the missing recordings.

The listener received only mono audio. We locked the model and scoring rule before selection and pinned the roster before scoring. Archive labels can be noisy, particularly when an opening contains tuning or a different passage. All admitted predictions remain in the score. Source identifiers refer to public Internet Archive items. Exact corpus provenance and the limits of duplicate detection are in the protocol.

## Confidence on this sample

Expected calibration error across five equal-width bins was 0.074. Higher values indicate a larger average discrepancy between confidence and observed accuracy. The last bin includes 100%.

| Confidence | Count | Mean estimate | Observed accuracy |
|---|---:|---:|---:|
| 0–20% | 17 | 15.6% | 23.5% |
| 20–40% | 43 | 29.8% | 46.5% |
| 40–60% | 41 | 51.4% | 73.2% |
| 60–80% | 55 | 70.7% | 80.0% |
| 80–100% | 155 | 93.2% | 92.9% |

## Coverage and errors by raga

One or two performances provide very little evidence. The last column shows the most common wrong first choice, with ties broken alphabetically.

| Credited raga | Leads | Recordings | Missing to 25 | First | Top three | Most frequent error |
|---|---:|---:|---:|---:|---:|---|
| Aṭāna | 5 | 7 | 18 | 6 | 6 | Pūrvīkaḷyāṇi (1) |
| Behāg | 4 | 6 | 19 | 5 | 6 | Sindhubhairavi (1) |
| Bhairavi | 7 | 11 | 14 | 8 | 9 | Dhanyāsi (1) |
| Bilahari | 3 | 4 | 21 | 3 | 3 | Śankarābharaṇaṁ (1) |
| Bēgaḍa | 6 | 10 | 15 | 10 | 10 | — |
| Dhanyāsi | 4 | 4 | 21 | 3 | 3 | Ṣanmukhapriya (1) |
| Dēvagāndhāri | 4 | 4 | 21 | 4 | 4 | — |
| Gauḷa | 5 | 5 | 20 | 3 | 3 | Karaharapriya (1) |
| Harikāmbhōji | 5 | 7 | 18 | 4 | 6 | Kāṁbhōji (3) |
| Hussēnī | 1 | 1 | 24 | 1 | 1 | — |
| Kalyāṇi | 8 | 15 | 10 | 13 | 13 | Sindhubhairavi (1) |
| Kamās | 6 | 9 | 16 | 7 | 9 | Kāṁbhōji (2) |
| Karaharapriya | 7 | 11 | 14 | 7 | 9 | Bhairavi (1) |
| Kāmavardani | 6 | 8 | 17 | 8 | 8 | — |
| Kānaḍa | 1 | 1 | 24 | 1 | 1 | — |
| Kāpi | 2 | 2 | 23 | 1 | 1 | Behāg (1) |
| Kāṁbhōji | 9 | 14 | 11 | 7 | 13 | Kēdāragauḷa (3) |
| Kēdāragauḷa | 2 | 3 | 22 | 3 | 3 | — |
| Madhyamāvati | 7 | 11 | 14 | 7 | 11 | Śrī (2) |
| Mukhāri | 4 | 4 | 21 | 3 | 4 | Bhairavi (1) |
| Māyāmāḷavagauḷa | 7 | 9 | 16 | 8 | 8 | Kāmavardani (1) |
| Mōhanaṁ | 8 | 14 | 11 | 12 | 13 | Karaharapriya (1) |
| Nāṭa | 6 | 11 | 14 | 9 | 11 | Aṭāna (1) |
| Nāṭakurinji | 2 | 2 | 23 | 2 | 2 | — |
| Pūrvīkaḷyāṇi | 6 | 8 | 17 | 8 | 8 | — |
| Rītigauḷa | 7 | 9 | 16 | 6 | 8 | Varāḷi (1) |
| Sahānā | 8 | 10 | 15 | 9 | 9 | Sāma (1) |
| Sencuruṭṭi | 2 | 2 | 23 | 1 | 1 | Śankarābharaṇaṁ (1) |
| Sindhubhairavi | 7 | 12 | 13 | 11 | 11 | Behāg (1) |
| Suraṭi | 8 | 13 | 12 | 9 | 10 | Kēdāragauḷa (1) |
| Sāma | 3 | 4 | 21 | 3 | 3 | Śankarābharaṇaṁ (1) |
| Sāvēri | 2 | 4 | 21 | 4 | 4 | — |
| Tōḍi | 9 | 21 | 4 | 15 | 19 | Dhanyāsi (2) |
| Varāḷi | 5 | 6 | 19 | 5 | 5 | Karaharapriya (1) |
| Yadukula kāṁbōji | 4 | 6 | 19 | 4 | 6 | Kēdāragauḷa (1) |
| Ānandabhairavi | 8 | 15 | 10 | 13 | 13 | Karaharapriya (1) |
| Śankarābharaṇaṁ | 10 | 14 | 11 | 12 | 12 | Sencuruṭṭi (1) |
| Śrī | 4 | 4 | 21 | 0 | 1 | Madhyamāvati (2) |
| Śrīranjani | 2 | 3 | 22 | 2 | 2 | Nāṭakurinji (1) |
| Ṣanmukhapriya | 7 | 7 | 18 | 5 | 7 | Bhairavi (1) |

## Sampling by credited lead

These counts describe the sample. Differences in audio quality, era, instrument and repertoire confound comparisons among artists.

| Lead | Ragas | Recordings | First |
|---|---:|---:|---:|
| Chembai Vaidyanatha Bhagavatar | 2 | 2 | 1 |
| D K Pattammal | 16 | 16 | 14 |
| Emani Sankara Sastry | 19 | 30 | 24 |
| Hyderabad Brothers | 1 | 1 | 1 |
| Kalpakam Swaminathan | 1 | 1 | 1 |
| Karukurichi P Arunachalam | 1 | 1 | 0 |
| M Balamuralikrishna | 5 | 5 | 4 |
| Manakkal Rangarajan | 14 | 21 | 15 |
| Priyadarshini Varadarajan | 4 | 4 | 4 |
| R K Srikantan | 27 | 44 | 35 |
| R K Suryanarayana | 17 | 21 | 11 |
| S Balachandar | 5 | 6 | 5 |
| Sandhyavandanam Srinivasa Rao | 25 | 49 | 40 |
| T Chowdiah | 1 | 1 | 0 |
| T M Thyagarajan | 18 | 23 | 17 |
| T N Krishnan | 18 | 25 | 22 |
| T N Seshagopalan | 23 | 43 | 38 |
| T R Mahalingam | 11 | 15 | 8 |
| Tiruvengadu P Subramanyam Pillai | 1 | 1 | 1 |
| Veena Kinhal | 2 | 2 | 1 |
