# interactive figure showing how the lags of `SKLearnModel`s are extracted
from pathlib import Path
from typing import Literal
from uuid import uuid4

from IPython.display import HTML


def show_lags_explorer(preset: Literal["training", "forecast", "covariates"]) -> HTML:
    """Returns an interactive figure which shows the time steps that an `SKLearnModel` reads and predicts.

    Parameters
    ----------
    preset
        The part to explore: how the training table is created (`"training"`), how `predict()` generates
        forecasts (`"forecast"`), or how the lags of the target and future covariates are read (`"covariates"`).
    """
    presets = ["training", "forecast", "covariates"]
    if preset not in presets:
        raise ValueError(f"`preset` must be one of {presets}. Given: {preset!r}.")
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # the unique id allows to show multiple figures on the same page
    return HTML(
        html.replace("__ID__", f"lags-explorer-{uuid4().hex}").replace(
            "__PRESET__", preset
        )
    )
