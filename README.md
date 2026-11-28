# FedSat-AI

Federated learning across simulated satellites: each satellite trains locally on its own synthetic data and a server combines the models with federated averaging, with communication-delay and accuracy plots.

## Contents
Layout: `src/` modules, `scripts/run_federated_training.py`, `tests/`, `results/`.
`fedavg.py` and `federated_server.py` (aggregation); `satellite_client.py`; `model.py`; `data_generator.py` (synthetic, non-identical data per satellite); `training.py`, `run_federated_training.py`, `main.py`; `evaluation.py`; tests `test_*.py` for the data generator, evaluation, averaging, model and client; result figures and `metrics.json`, `partition_summary.csv`.

## Run
```
pip install -r requirements.txt
python main.py
python -m pytest
```
88 tests pass.

## Limits
Synthetic data and simulated satellites and links only. Results show the method working on generated data, not on real satellite imagery or telemetry.

Licence: MIT.
