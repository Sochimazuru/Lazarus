# Lazarus evaluation

Index: 111 papers, 11,398 chunks, 72,989 relations. Test set: 100 generated questions with a known source passage + 10 unanswerable.

## Retrieval

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@8 | Hit@10 | MRR | nDCG@10 | Paper hit@5 | Paper precision@5 |
|---|---|---|---|---|---|---|---|---|---|
| hybrid | 0.64 | 0.84 | 0.90 | 0.91 | 0.94 | 0.75 | 0.80 | 1.00 | 0.95 |
| vector | 0.68 | 0.79 | 0.88 | 0.91 | 0.92 | 0.76 | 0.80 | 1.00 | 0.95 |
| keyword | 0.22 | 0.39 | 0.51 | 0.62 | 0.66 | 0.34 | 0.42 | 0.74 | 0.45 |
| graph | 0.12 | 0.21 | 0.30 | 0.41 | 0.48 | 0.20 | 0.27 | 0.87 | 0.50 |

Hit@k = the passage the question was written from is in the top k (equals Recall@k: one relevant chunk per question). Retrieval latency: p50 3.981 s, p95 5.965 s (100 questions).

## Answers

| Metric | Value |
|---|---|
| Faithfulness (claims supported by retrieved passages) | 0.811 |
| Answer correctness vs reference (1 / 0.5 / 0) | 0.787 |
| Fully correct answers | 0.625 |
| Answer relevance | 1.0 |
| Answers with citations | 1.0 |
| Citations include the source paper | 1.0 |
| False refusals on answerable questions | 0.075 |
| Abstention on unanswerable questions | 0.9 |
| Hallucinated an answer to an unanswerable question | 0.1 |
| Mean confidence when correct / not | 0.621 / 0.582 |
| Answer latency p50 (retrieve + answer) | 5.285 s |

40 answerable and 10 unanswerable questions. Faithfulness, correctness, relevance and abstention are judged by the same small model that answers, so read them as indicative.
