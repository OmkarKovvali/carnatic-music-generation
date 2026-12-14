# Frozen raw audio results

[Protocol](../BLIND.md) · [Accepted sources](blind.csv) · [Coverage CSV](blind-coverage.csv) · [Ranked answers](blind-ranks.csv) · [Scores](blind-predictions.json) · [Metrics](blind-results.json)

**141/182 correct (77.5%)** on the first 90 seconds. The top three included the credited label on 160/182 (87.9%). Processing failures count as misses (0). The 95% interval from 10,000 resamples of whole leads is 65.5% to 85.9%.

This partial benchmark covers 37/40 classes, 33 leads and 182/1,000 target recordings. The shortfall is 818. Ragas and performers contribute unequal numbers of items. Equal weighting by represented raga gives 75.1% recall. Equal weighting by lead gives 74.5% accuracy. Neither can substitute for the missing recordings.

The listener received only mono audio. We locked the model and scoring rule before selection and pinned the roster before scoring. Archive labels can be noisy, particularly when an opening contains tuning or a different passage. All admitted predictions remain in the score. Source identifiers refer to public Internet Archive items. Exact corpus provenance and the limits of duplicate detection are in the protocol.

## Confidence on this sample

Expected calibration error across five equal-width bins was 0.042. Higher values indicate a larger average discrepancy between confidence and observed accuracy. The last bin includes 100%.

| Confidence | Count | Mean estimate | Observed accuracy |
|---|---:|---:|---:|
| 0–20% | 6 | 16.5% | 0.0% |
| 20–40% | 26 | 30.3% | 34.6% |
| 40–60% | 19 | 49.6% | 63.2% |
| 60–80% | 30 | 70.3% | 73.3% |
| 80–100% | 101 | 95.0% | 97.0% |

## Coverage and errors by raga

One or two performances provide very little evidence. The last column shows the most common wrong first choice, with ties broken alphabetically.

| Credited raga | Leads | Recordings | Missing to 25 | First | Top three | Most frequent error |
|---|---:|---:|---:|---:|---:|---|
| Aṭāna | 5 | 7 | 18 | 6 | 6 | Sindhubhairavi (1) |
| Behāg | 4 | 4 | 21 | 4 | 4 | — |
| Bhairavi | 4 | 4 | 21 | 2 | 3 | Mukhāri (1) |
| Bilahari | 5 | 6 | 19 | 4 | 5 | Aṭāna (1) |
| Bēgaḍa | 0 | 0 | 25 | 0 | 0 | — |
| Dhanyāsi | 4 | 4 | 21 | 3 | 3 | Karaharapriya (1) |
| Dēvagāndhāri | 3 | 3 | 22 | 3 | 3 | — |
| Gauḷa | 1 | 1 | 24 | 1 | 1 | — |
| Harikāmbhōji | 3 | 3 | 22 | 2 | 3 | Kāṁbhōji (1) |
| Hussēnī | 2 | 2 | 23 | 1 | 1 | Māyāmāḷavagauḷa (1) |
| Kalyāṇi | 6 | 10 | 15 | 9 | 10 | Śankarābharaṇaṁ (1) |
| Kamās | 6 | 6 | 19 | 5 | 6 | Kāṁbhōji (1) |
| Karaharapriya | 5 | 5 | 20 | 4 | 5 | Kānaḍa (1) |
| Kāmavardani | 6 | 6 | 19 | 6 | 6 | — |
| Kānaḍa | 12 | 12 | 13 | 11 | 11 | Karaharapriya (1) |
| Kāpi | 5 | 6 | 19 | 5 | 6 | Karaharapriya (1) |
| Kāṁbhōji | 8 | 10 | 15 | 8 | 9 | Sahānā (1) |
| Kēdāragauḷa | 3 | 3 | 22 | 2 | 2 | Yadukula kāṁbōji (1) |
| Madhyamāvati | 4 | 4 | 21 | 2 | 2 | Karaharapriya (1) |
| Mukhāri | 6 | 6 | 19 | 5 | 6 | Sencuruṭṭi (1) |
| Māyāmāḷavagauḷa | 2 | 3 | 22 | 3 | 3 | — |
| Mōhanaṁ | 5 | 5 | 20 | 5 | 5 | — |
| Nāṭa | 7 | 8 | 17 | 5 | 6 | Karaharapriya (1) |
| Nāṭakurinji | 4 | 4 | 21 | 3 | 4 | Kāṁbhōji (1) |
| Pūrvīkaḷyāṇi | 5 | 6 | 19 | 5 | 5 | Kāmavardani (1) |
| Rītigauḷa | 4 | 4 | 21 | 2 | 3 | Mukhāri (1) |
| Sahānā | 5 | 5 | 20 | 3 | 4 | Bhairavi (1) |
| Sencuruṭṭi | 3 | 3 | 22 | 1 | 1 | Kāpi (1) |
| Sindhubhairavi | 5 | 5 | 20 | 5 | 5 | — |
| Suraṭi | 2 | 2 | 23 | 2 | 2 | — |
| Sāma | 4 | 5 | 20 | 5 | 5 | — |
| Sāvēri | 7 | 8 | 17 | 7 | 7 | Nāṭa (1) |
| Tōḍi | 4 | 4 | 21 | 2 | 4 | Karaharapriya (1) |
| Varāḷi | 0 | 0 | 25 | 0 | 0 | — |
| Yadukula kāṁbōji | 0 | 0 | 25 | 0 | 0 | — |
| Ānandabhairavi | 3 | 3 | 22 | 2 | 2 | Sāvēri (1) |
| Śankarābharaṇaṁ | 5 | 6 | 19 | 4 | 5 | Behāg (1) |
| Śrī | 4 | 5 | 20 | 2 | 4 | Hussēnī (1) |
| Śrīranjani | 2 | 2 | 23 | 1 | 2 | Nāṭakurinji (1) |
| Ṣanmukhapriya | 2 | 2 | 23 | 1 | 1 | Sindhubhairavi (1) |

## Sampling by credited lead

These counts describe the sample. Differences in audio quality, era, instrument and repertoire confound comparisons among artists.

| Lead | Ragas | Recordings | First |
|---|---:|---:|---:|
| Anantalakshmi Sadagopan | 3 | 3 | 3 |
| Ariyakudi Ramanuja Iyengar | 5 | 5 | 4 |
| B Rajam Iyer | 15 | 15 | 14 |
| B S Raja Iyengar | 10 | 10 | 9 |
| Bombay Lakshmi Rajagopalan | 7 | 8 | 6 |
| Bombay Sisters | 2 | 2 | 2 |
| C Sundaramma | 2 | 2 | 2 |
| Chittibabu | 1 | 1 | 1 |
| Chittoor V Nagaiah | 2 | 2 | 0 |
| D Pasupati | 19 | 32 | 27 |
| Geetha Rajashekar | 2 | 2 | 2 |
| Jon B Higgins | 3 | 3 | 2 |
| K Sivaprasad | 2 | 2 | 0 |
| Kadri Gopalnath | 3 | 3 | 1 |
| Kunnakudi Vaidyanathan | 2 | 2 | 2 |
| M M Dhandapani Desikar | 7 | 7 | 6 |
| Maharajapuram Srinivasan | 8 | 8 | 0 |
| N C Vasanthakokilam | 5 | 5 | 3 |
| N Ramani | 3 | 3 | 3 |
| Narayana Iyengar | 2 | 2 | 1 |
| Papanasam Ashok Ramani | 7 | 7 | 7 |
| S V Subbiah Bhagavathar | 6 | 6 | 3 |
| Sikkil Sisters | 3 | 3 | 2 |
| Sudha Ragunathan | 2 | 2 | 2 |
| Sukanya Prabhakar | 1 | 1 | 1 |
| T V Sankaranarayanan | 13 | 16 | 16 |
| Thanjavur Sankara Iyer | 7 | 7 | 6 |
| Trichur V Ramachandran | 4 | 4 | 3 |
| U Srinivas | 2 | 2 | 1 |
| V Lalita | 11 | 11 | 7 |
| V V Sadagopan | 2 | 2 | 2 |
| Vasumathi Nagarajan | 2 | 2 | 1 |
| Yogeesha Sharma Ballapadavu | 2 | 2 | 2 |
