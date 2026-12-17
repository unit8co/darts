# DLinear on ETTh1

This example reproduces one experiment from [Zeng et al., *Are Transformers Effective for Time Series Forecasting?*, Table 2](https://arxiv.org/pdf/2205.13504#page=5).
It forecasts all seven hourly measurements in [ETTh1](https://github.com/zhouhaoyi/ETDataset) for the next 96 hours from the previous 336.

## Run

Run this command from the repository root to use a temporary Python environment with the local checkout. The first run downloads ETTh1 through the Darts dataset loader. Model checkpoints use a temporary directory.

```bash
uv run --no-project --isolated --python 3.12 --with-editable '.[torch]' python examples/benchmarks/dlinear_etth1.py
```

## Reference results

| Multivariate, 96 hours | MSE | MAE |
| --- | ---: | ---: |
| Paper, Table 2, DLinear | 0.375 | 0.399 |
| Darts, seed 2021 | 0.370929 | 0.392713 |

Two runs with Python 3.12.11, PyTorch 2.15.0, Lightning 2.6.6 and NumPy 2.5.5 on an Apple silicon CPU gave the same six decimal places.
These values are a reproduction check for this configuration. The paper rounds its results to three decimal places. Darts orders training windows differently and keeps validation batches in a fixed order, while the [authors' loader](https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/data_provider/data_factory.py) shuffles validation windows. With incomplete batches dropped, even the validation subset can vary. Random initialization and library versions can also affect the selected checkpoint.

## Protocol

- **Split.** Follow the [hourly ETT loader](https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/data_provider/data_loader.py). Train on rows `[0, 8640)`, validate on `[8640, 11520)` and test on `[11520, 14400)`. These are fixed 30-day months. Leave the remaining rows unused.
- **Preprocessing.** Fit a standard scaler for each channel on the training rows alone. Carry 336 preceding hours into each later split as input context. The first scored target is the first hour of the split.
- **Training.** Use the [authors' ETTh1 settings](https://github.com/cure-lab/LTSF-Linear/blob/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6/scripts/EXP-LongForecasting/Linear/etth1.sh), shared weights across channels, random initialization, a 25-hour moving average and batches of 32. Minimize MSE with Adam. Start at 0.005 and halve the learning rate after epoch two and each subsequent epoch. Train for at most ten epochs with patience three and restore the lowest validation loss checkpoint.
- **Scoring.** Advance by one hour without retraining. Each forecast uses only observations available at that origin. Average the standardized squared and absolute errors across all 96 steps and seven channels, then across all 2,785 complete test windows. Scoring only the last point or skipping overlapping windows answers a different question.
