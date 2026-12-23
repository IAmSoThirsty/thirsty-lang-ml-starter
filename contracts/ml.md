# Local model experiment contract

Records are JSON objects with exactly `x` (two finite numeric features
between -10000 and 10000) and `y` (binary class for supervised
classification or a finite bounded target for regression). Dataset size
30–512. For clustering, labels are ignored. Invalid documents, duplicate
feature rows, and missing classification labels in any split are refused.

A seeded split produces disjoint training, validation and test partitions.
Scaling and fitting use the training rows only. Up to three fixed settings
are evaluated on validation rows, preserving the first of tied candidates;
only the chosen model is evaluated on test. Each report contains sizes,
partition hashes, validation scores and the final held-out metric. Logistic,
tree and neural examples use accuracy; linear uses mean absolute error;
cluster uses silhouette on held-out predictions in the training scaler's
space. These are synthetic fixtures, not performance guarantees.
The numerical algorithms are from pinned scikit-learn. The process limits
rows, features, trials, estimator iterations and library threads. It does
not implement OS-level memory isolation.

Use `--grant train` to fit. `predict` and `serve` also need `--grant predict`.
The native Thirsty-Lang gate is checked before training and every prediction.
The local server listens on 127.0.0.1 only and prints its port as JSON.
Send POST /predict with JSON `{"x":[[0.2,0.1]]}`; requests are bounded to 16
rows and 4096 body bytes. Replies contain only predictions or a fixed error
code. A CLI grant is a local operator switch, not an authorization protocol
for exposing the endpoint to third parties. Stop the server with Ctrl+C.
No model or dataset is serialized to disk by the application.
