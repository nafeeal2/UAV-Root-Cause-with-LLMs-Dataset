# UAV Root-Cause Diagnosis Benchmark

A benchmark of **192 real-world UAV incident cases** for post-flight root-cause diagnosis. Each case comes from the ArduPilot and PX4 discussion forums and is annotated with its observed **symptoms** and expert-identified **root causes**.

This dataset accompanies the paper:

> **Post-Flight UAV Root-Cause Diagnosis with LLMs and Thread-Aware Retrieval-Augmented Generation**
> Pranav Sai, Yesin Qasem, Rakhshanda Redwan, Md Nafee Al Islam

## Task

Given an incident description, a system must return a **ranked list of the five most likely root causes**, chosen from a fixed taxonomy of 17 classes.

The inputs for each case are:

| Input | Field | Description |
|---|---|---|
| Issue summary | `Thread Title` | One-line description of the failure |
| Observed symptoms | `Symptom(s)` | Anomaly classes observed during the flight (from a 21-label set) |
| Post-flight narrative | `first_author_post` | The pilot's account of the flight, the failure, and any troubleshooting already tried |

The reference answer is one or more root-cause labels per case.

## Dataset contents

```
Validation/
  blind_inputs.json   # 89 cases: model inputs, no labels
  gold_labels.json    # reference root causes for the 89 cases
Test/
  blind_inputs.json   # 103 cases: model inputs, no labels
  gold_labels.json    # reference root causes for the 103 cases
```

| Split | Cases | ArduPilot | PX4 | Cases with >1 root cause |
|---|---|---|---|---|
| Validation | 89 | 30 | 59 | 15 |
| Test | 103 | 53 | 50 | 26 |
| **Total** | **192** | **83** | **109** | **41** |

Use the validation split for development, configuration and ablations. Use the test split only for final evaluation.

### `blind_inputs.json`

A list of case objects:

```json
{
  "case_id": "ardupilot:100845",
  "source": "ardupilot",
  "Thread Number": "1",
  "Thread Title": "land surface tracking problem terrain agricultural drone",
  "Thread Link": "https://discuss.ardupilot.org/t/land-surface-tracking-problem-terrain-agricultural-drone/100845",
  "Symptom(s)": "Altitude data, Navigation",
  "first_author_post": "Hello everyone.\nI made a 10lt Agricultural Drone. ..."
}
```

| Field | Description |
|---|---|
| `case_id` | Unique ID in the form `<forum>:<thread id>`, e.g. `px4:42808` is `https://discuss.px4.io/t/42808` |
| `source` | `ardupilot` or `px4` |
| `Thread Number` | Case number from the original annotation sheet. Not used in evaluation |
| `Thread Title` | Forum thread title, used as the issue summary |
| `Thread Link` | URL of the source thread |
| `Symptom(s)` | Comma-separated symptom labels |
| `first_author_post` | Opening post of the thread, used as the post-flight narrative |

### `gold_labels.json`

A mapping from `case_id` to its list of reference root causes:

```json
{
  "ardupilot:100845": ["Tuning issue"],
  "ardupilot:107514": ["Hardware", "Tuning issue"]
}
```

## Taxonomy

Both label sets come from the taxonomy of Al Islam (*Source of Taxonomy*, cited in the paper).

**Symptoms (21):** Attitude; Altitude data; Command; Compass; CTUN; Distance measure; EKF; GPS; Gyroscope; Interference; Linear motion; Local position; Magnetometer; Manual control; Navigation; Power; Pressure; RC-in-out; Temperature; Tuning; Vibration-Accel.

**Root causes (17):** Barometer issues; Calibration; Compass/Magnetometer issues; Damping; Electrical; GPS issue; Gyroscope issues; Hardware; Heating; Motor/ESC; Power issue; Sensor; Software; Tuning issue; Wear and tear; Weather; Wire management.

Root-cause label counts (a case can have more than one):

| Root cause | Validation | Test |
|---|---|---|
| Tuning issue | 50 | 21 |
| Hardware | 25 | 17 |
| Wire management | 3 | 16 |
| Motor/ESC | 6 | 15 |
| Calibration | 4 | 15 |
| Sensor | 1 | 9 |
| Software | 6 | 8 |
| Compass/Magnetometer issues | 3 | 7 |
| Damping | 1 | 6 |
| Power issue | 4 | 5 |
| GPS issue | 0 | 4 |
| Electrical | 1 | 2 |
| Heating | 0 | 1 |
| Barometer issues | 0 | 1 |
| Gyroscope issues | 0 | 1 |
| Wear and tear | 0 | 1 |
| Weather | 0 | 0 |

## Annotation

Threads were sampled at random from the two forums. Only threads in which the discussion identified a root cause were kept. The first author annotated each case with symptoms and root causes. A co-author then reviewed every annotation, and disagreements were resolved by discussion. Labels follow the diagnosis given by experts in the thread and, where available, the fix the original poster confirmed.

## Evaluation protocol

A system outputs five distinct labels from the 17 root causes, ranked from most to least likely.

- **Hit@K** (K = 1…5): the fraction of cases where at least one reference root cause is among the first K predictions.
- **MRR@5**: the mean of 1/r, where r is the rank of the first correct prediction, with a score of 0 when none of the five is correct.

If your system retrieves from the ArduPilot or PX4 forums, **exclude each case's own thread** (identified by `case_id` / `Thread Link`) from retrieval when diagnosing that case. Otherwise the model can read the reference diagnosis.

A minimal scorer:

```python
import json

def score(predictions_path, gold_path):
    # predictions: {"case_id": ["label1", ..., "label5"], ...}
    preds = json.load(open(predictions_path, encoding="utf-8"))
    gold = json.load(open(gold_path, encoding="utf-8"))
    hits = {k: 0 for k in range(1, 6)}
    rr = 0.0
    for cid, refs in gold.items():
        ranked = preds.get(cid, [])[:5]
        first = next((i + 1 for i, y in enumerate(ranked) if y in refs), None)
        if first:
            rr += 1 / first
            for k in range(first, 6):
                hits[k] += 1
    n = len(gold)
    return {**{f"Hit@{k}": hits[k] / n for k in hits}, "MRR@5": rr / n}

print(score("my_test_predictions.json", "Test/gold_labels.json"))
```

## Reference results (test split)

From the paper, using GPT-4.1-mini as the diagnosis model:

| Method | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 |
|---|---|---|---|---|
| LLM-only | 33.01 | 59.22 | 69.90 | 0.4693 |
| Post-level RAG | 41.75 | 67.96 | 78.64 | 0.5583 |
| Search-enabled agent | 36.89 | 60.19 | 77.67 | 0.5078 |
| Thread-aware RAG (paper) | 43.69 | 68.93 | 83.50 | 0.5767 |

## Limitations

- The splits are small, so one test case is about 1 percentage point.
- Symptom labels come from human annotation, not from a running anomaly detector.
- All cases come from public forums, so large language models may have seen these threads during pretraining. Excluding each case's thread from retrieval does not remove this risk.
- Cases come from incidents that were posted and resolved publicly, which may differ from incidents that never reach a forum.

## Citation

If you use this dataset, please cite the paper:

```bibtex
@misc{sai2026uavrootcause,
  title  = {Post-Flight {UAV} Root-Cause Diagnosis with {LLMs} and Thread-Aware Retrieval-Augmented Generation},
  author = {Sai, Pranav and Qasem, Yesin and Redwan, Rakhshanda and Al Islam, Md Nafee},
  year   = {2026},
  note   = {Dataset: https://github.com/nafeeal2/UAV-Root-Cause-with-LLMs-Dataset}
}
```

## Source content

The narratives and titles are excerpts of public posts on the [ArduPilot](https://discuss.ardupilot.org) and [PX4](https://discuss.px4.io) discussion forums. Each case links to its original thread. The posts remain the work of their original authors.

## Contact

Md Nafee Al Islam, University of San Diego — mislam@sandiego.edu
