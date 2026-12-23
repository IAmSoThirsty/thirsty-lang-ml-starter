# Thirsty-Lang ML Starter

Train and evaluate small models offline, with native Thirsty-Lang 0.9.25
admission checks on training and prediction. [Scikit-learn](https://scikit-learn.org/stable/)
provides the algorithms and metrics, not Thirsty-Lang. The fixture uses
synthetic tabular data. No external data, credentials, or APIs are required.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
tl-ml --grant train --kind logistic train
tl-ml --grant train --grant predict --kind tree predict '[[0.1,0.2]]'
tl-ml --grant train --grant predict serve
```

The CLI supports logistic regression, linear regression, decision trees,
K-means and a small neural network. See [the run contract](contracts/ml.md)
for the exact experimental procedure and localhost prediction endpoint. MIT.
