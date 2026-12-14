# Frozen raw audio results

[Protocol](../BLIND.md) · [Accepted sources](blind.csv) · [Coverage CSV](blind-coverage.csv) · [Ranked answers](blind-ranks.csv) · [Scores](blind-predictions.json) · [Metrics](blind-results.json)

See [first intake](../RESULTS.md), [additional intake](../additional/RESULTS.md) and [overlap audit](../BLIND.md#overlap-audit).

**383/493 correct (77.7%)** on the first 90 seconds. The top three included the credited label on 436/493 (88.4%). Processing failures count as misses (0). The 95% interval from 10,000 resamples of whole leads is 71.7% to 82.3%.

This partial benchmark covers 40/40 classes, 53 leads and 493/1,000 target recordings. The shortfall is 507. Ragas and performers contribute unequal numbers of items. Equal weighting by represented raga gives 76.5% recall. Equal weighting by lead gives 73.2% accuracy. Neither can substitute for the missing recordings.

The listener received only mono audio. We locked the model and scoring rule before selection and pinned the roster before scoring. Archive labels can be noisy, particularly when an opening contains tuning or a different passage. All admitted predictions remain in the score. Source identifiers refer to public Internet Archive items. Exact corpus provenance and the limits of duplicate detection are in the protocol.

## Confidence on this sample

Expected calibration error across five equal-width bins was 0.057. Higher values indicate a larger average discrepancy between confidence and observed accuracy. The last bin includes 100%.

| Confidence | Count | Mean estimate | Observed accuracy |
|---|---:|---:|---:|
| 0–20% | 23 | 15.8% | 17.4% |
| 20–40% | 69 | 30.0% | 42.0% |
| 40–60% | 60 | 50.8% | 70.0% |
| 60–80% | 85 | 70.6% | 77.6% |
| 80–100% | 256 | 93.9% | 94.5% |

## Coverage and errors by raga

One or two performances provide very little evidence. The last column shows the most common wrong first choice, with ties broken alphabetically.

| Credited raga | Leads | Recordings | Missing to 25 | First | Top three | Most frequent error |
|---|---:|---:|---:|---:|---:|---|
| Aṭāna | 10 | 14 | 11 | 12 | 12 | Pūrvīkaḷyāṇi (1) |
| Behāg | 8 | 10 | 15 | 9 | 10 | Sindhubhairavi (1) |
| Bhairavi | 11 | 15 | 10 | 10 | 12 | Ānandabhairavi (2) |
| Bilahari | 8 | 10 | 15 | 7 | 8 | Aṭāna (1) |
| Bēgaḍa | 6 | 10 | 15 | 10 | 10 | — |
| Dhanyāsi | 8 | 8 | 17 | 6 | 6 | Karaharapriya (1) |
| Dēvagāndhāri | 7 | 7 | 18 | 7 | 7 | — |
| Gauḷa | 6 | 6 | 19 | 4 | 4 | Karaharapriya (1) |
| Harikāmbhōji | 8 | 10 | 15 | 6 | 9 | Kāṁbhōji (4) |
| Hussēnī | 3 | 3 | 22 | 2 | 2 | Māyāmāḷavagauḷa (1) |
| Kalyāṇi | 14 | 25 | 0 | 22 | 23 | Sindhubhairavi (1) |
| Kamās | 12 | 15 | 10 | 12 | 15 | Kāṁbhōji (3) |
| Karaharapriya | 12 | 16 | 9 | 11 | 14 | Bhairavi (1) |
| Kāmavardani | 12 | 14 | 11 | 14 | 14 | — |
| Kānaḍa | 13 | 13 | 12 | 12 | 12 | Karaharapriya (1) |
| Kāpi | 7 | 8 | 17 | 6 | 7 | Behāg (1) |
| Kāṁbhōji | 17 | 24 | 1 | 15 | 22 | Kēdāragauḷa (3) |
| Kēdāragauḷa | 5 | 6 | 19 | 5 | 5 | Yadukula kāṁbōji (1) |
| Madhyamāvati | 11 | 15 | 10 | 9 | 13 | Śrī (2) |
| Mukhāri | 10 | 10 | 15 | 8 | 10 | Bhairavi (1) |
| Māyāmāḷavagauḷa | 9 | 12 | 13 | 11 | 11 | Kāmavardani (1) |
| Mōhanaṁ | 13 | 19 | 6 | 17 | 18 | Karaharapriya (1) |
| Nāṭa | 13 | 19 | 6 | 14 | 17 | Śankarābharaṇaṁ (2) |
| Nāṭakurinji | 6 | 6 | 19 | 5 | 6 | Kāṁbhōji (1) |
| Pūrvīkaḷyāṇi | 11 | 14 | 11 | 13 | 13 | Kāmavardani (1) |
| Rītigauḷa | 11 | 13 | 12 | 8 | 11 | Mukhāri (1) |
| Sahānā | 13 | 15 | 10 | 12 | 13 | Bhairavi (1) |
| Sencuruṭṭi | 5 | 5 | 20 | 2 | 2 | Kāpi (1) |
| Sindhubhairavi | 12 | 17 | 8 | 16 | 16 | Behāg (1) |
| Suraṭi | 10 | 15 | 10 | 11 | 12 | Kēdāragauḷa (1) |
| Sāma | 7 | 9 | 16 | 8 | 8 | Śankarābharaṇaṁ (1) |
| Sāvēri | 9 | 12 | 13 | 11 | 11 | Nāṭa (1) |
| Tōḍi | 13 | 25 | 0 | 17 | 23 | Dhanyāsi (2) |
| Varāḷi | 5 | 6 | 19 | 5 | 5 | Karaharapriya (1) |
| Yadukula kāṁbōji | 4 | 6 | 19 | 4 | 6 | Kēdāragauḷa (1) |
| Ānandabhairavi | 11 | 18 | 7 | 15 | 15 | Karaharapriya (1) |
| Śankarābharaṇaṁ | 15 | 20 | 5 | 16 | 17 | Behāg (1) |
| Śrī | 8 | 9 | 16 | 2 | 5 | Madhyamāvati (3) |
| Śrīranjani | 4 | 5 | 20 | 3 | 4 | Nāṭakurinji (2) |
| Ṣanmukhapriya | 9 | 9 | 16 | 6 | 8 | Bhairavi (1) |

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
| Chembai Vaidyanatha Bhagavatar | 2 | 2 | 1 |
| Chittibabu | 1 | 1 | 1 |
| Chittoor V Nagaiah | 2 | 2 | 0 |
| D K Pattammal | 16 | 16 | 14 |
| D Pasupati | 19 | 32 | 27 |
| Emani Sankara Sastry | 19 | 30 | 24 |
| Geetha Rajashekar | 2 | 2 | 2 |
| Hyderabad Brothers | 1 | 1 | 1 |
| Jon B Higgins | 3 | 3 | 2 |
| K Sivaprasad | 2 | 2 | 0 |
| Kadri Gopalnath | 3 | 3 | 1 |
| Kalpakam Swaminathan | 1 | 1 | 1 |
| Karukurichi P Arunachalam | 1 | 1 | 0 |
| Kunnakudi Vaidyanathan | 2 | 2 | 2 |
| M Balamuralikrishna | 5 | 5 | 4 |
| M M Dhandapani Desikar | 7 | 7 | 6 |
| Maharajapuram Srinivasan | 8 | 8 | 0 |
| Manakkal Rangarajan | 14 | 21 | 15 |
| N C Vasanthakokilam | 5 | 5 | 3 |
| N Ramani | 3 | 3 | 3 |
| Narayana Iyengar | 2 | 2 | 1 |
| Papanasam Ashok Ramani | 7 | 7 | 7 |
| Priyadarshini Varadarajan | 4 | 4 | 4 |
| R K Srikantan | 27 | 44 | 35 |
| R K Suryanarayana | 17 | 21 | 11 |
| S Balachandar | 5 | 6 | 5 |
| S V Subbiah Bhagavathar | 6 | 6 | 3 |
| Sandhyavandanam Srinivasa Rao | 25 | 49 | 40 |
| Sikkil Sisters | 3 | 3 | 2 |
| Sudha Ragunathan | 2 | 2 | 2 |
| Sukanya Prabhakar | 1 | 1 | 1 |
| T Chowdiah | 1 | 1 | 0 |
| T M Thyagarajan | 18 | 23 | 17 |
| T N Krishnan | 18 | 25 | 22 |
| T N Seshagopalan | 23 | 43 | 38 |
| T R Mahalingam | 11 | 15 | 8 |
| T V Sankaranarayanan | 13 | 16 | 16 |
| Thanjavur Sankara Iyer | 7 | 7 | 6 |
| Tiruvengadu P Subramanyam Pillai | 1 | 1 | 1 |
| Trichur V Ramachandran | 4 | 4 | 3 |
| U Srinivas | 2 | 2 | 1 |
| V Lalita | 11 | 11 | 7 |
| V V Sadagopan | 2 | 2 | 2 |
| Vasumathi Nagarajan | 2 | 2 | 1 |
| Veena Kinhal | 2 | 2 | 1 |
| Yogeesha Sharma Ballapadavu | 2 | 2 | 2 |
