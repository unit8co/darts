"""Reproduce the multivariate ETTh1, horizon 96 experiment in Zeng et al. (2023)."""

from tempfile import TemporaryDirectory

import numpy as np
import torch
from pytorch_lightning.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.datasets import ETTh1Dataset
from darts.metrics import mae, mse
from darts.models import DLinearModel

LOOKBACK = 336
HORIZON = 96
MONTH = 30 * 24  # The reference implementation uses fixed 30-day months.
TRAIN_END = 12 * MONTH
VAL_END = 16 * MONTH
TEST_END = 20 * MONTH


def prepare_data(series: TimeSeries) -> tuple[TimeSeries, TimeSeries, TimeSeries]:
    """Scale on training observations only and retain context for each split."""
    if len(series) < TEST_END:
        raise ValueError(f"Expected at least {TEST_END} hourly observations.")
    scaler = Scaler(StandardScaler())
    scaler.fit(series[:TRAIN_END])
    scaled = scaler.transform(series[:TEST_END]).astype(np.float32)
    return (
        scaled[:TRAIN_END],
        scaled[TRAIN_END - LOOKBACK : VAL_END],
        scaled[VAL_END - LOOKBACK :],
    )


def main() -> None:
    """Train once and score every complete 96-hour forecast on the held-out data."""
    train, val, test = prepare_data(ETTh1Dataset().load())
    with TemporaryDirectory() as work_dir:
        model = DLinearModel(
            input_chunk_length=LOOKBACK,
            output_chunk_length=HORIZON,
            shared_weights=True,
            const_init=False,
            kernel_size=25,
            batch_size=32,
            n_epochs=10,
            optimizer_kwargs={"lr": 0.005},
            # The authors' type1 schedule first halves the rate after epoch two.
            lr_scheduler_cls=torch.optim.lr_scheduler.MultiStepLR,
            lr_scheduler_kwargs={"milestones": list(range(2, 10)), "gamma": 0.5},
            random_state=2021,
            work_dir=work_dir,
            save_checkpoints=True,
            pl_trainer_kwargs={
                "accelerator": "cpu",
                "devices": 1,
                "deterministic": True,
                "callbacks": [EarlyStopping(monitor="val_loss", patience=3)],
            },
        )
        model.fit(
            train,
            val_series=val,
            load_best=True,
            dataloader_kwargs={"drop_last": True},
            verbose=False,
        )
        errors = model.backtest(
            test,
            start=LOOKBACK,
            start_format="position",
            forecast_horizon=HORIZON,
            stride=1,
            retrain=False,
            last_points_only=False,
            metric=[mse, mae],
            reduction=None,
        )
        expected_windows = TEST_END - VAL_END - HORIZON + 1
        if errors.shape != (expected_windows, 2) or not np.isfinite(errors).all():
            raise ValueError(f"Expected {expected_windows} finite MSE/MAE pairs.")
        print(f"Windows: {len(errors)}")
        print(f"MSE: {errors[:, 0].mean():.6f}  MAE: {errors[:, 1].mean():.6f}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
