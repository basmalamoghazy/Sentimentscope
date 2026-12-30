| Model | Validation | Test | Seeds |
|---|---|---|---|
| Original notebook model | 78.7 ± 0.6 | 77.8 ± 0.5 | 3 |
| + padding mask | 78.8 ± 0.5 | 77.7 ± 0.1 | 3 |
| + bidirectional attention | 79.6 ± 0.9 | 78.8 ± 0.1 | 3 |
| + 256 tokens (was 128) | 84.4 ± 0.5 | 83.1 ± 0.2 | 3 |
| + 512 tokens | 85.6 ± 0.5 | 85.0 ± 0.1 | 3 |
| Original, random split | 79.3 ± 0.9 | 77.6 ± 0.2 | 3 |
| TF-IDF + logistic regression | 90.0 | 90.5 | 1 |
| DistilBERT | 92.1 | 92.9 | 1 |
