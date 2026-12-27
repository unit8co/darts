import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.tests.parametrize_helpers import param_product
from darts.utils.data.tabularization.output_chunk import (
    DirectOutputStrategy,
    LastStepOutputStrategy,
)
from darts.utils.data.tabularization.tabularizer import Tabularizer


def _ts(components: str) -> TimeSeries:
    length = 3
    return TimeSeries.from_times_and_values(
        pd.RangeIndex(length),
        np.arange(length * len(components)).reshape(length, len(components)),
        columns=components,
    )


def _fit(config, target, past=None, future=None):
    return config.fit(
        _ts(target),
        _ts(past) if past else None,
        _ts(future) if future else None,
    )


class TestForecastConfig:
    @pytest.mark.parametrize(
        "multi_models,output_chunk_length,expected",
        [
            (True, 3, DirectOutputStrategy),
            (True, 1, DirectOutputStrategy),
            (False, 3, LastStepOutputStrategy),
            (False, 1, DirectOutputStrategy),
            (None, 3, DirectOutputStrategy),
            (None, 1, DirectOutputStrategy),
        ],
    )
    def test_strategy_selection(self, multi_models, output_chunk_length, expected):
        config = Tabularizer(
            lags=2,
            output_chunk_length=output_chunk_length,
            multi_models=multi_models,
        )

        assert isinstance(config.strategy, expected)

    def test_output_chunk_shift_is_applied_exactly_once(self):
        config = Tabularizer(
            lags=2,
            lags_future_covariates=[0, 1],
            output_chunk_shift=2,
        )

        assert config.lags_for("future").shared == (2, 3)

        _fit(config, ["target"], future=["f1", "f2"])
        assert config.lags_for("future").shared == (2, 3)
        assert config.fitted_component_lags("future") == {
            "f1": (2, 3),
            "f2": (2, 3),
        }

    @pytest.mark.parametrize(
        "multi_models,expected_strategy,expected_pred_dim,expected_offset",
        [
            (True, DirectOutputStrategy, 4, 0),
            (False, LastStepOutputStrategy, 1, 3),
        ],
    )
    def test_derived_properties(
        self, multi_models, expected_strategy, expected_pred_dim, expected_offset
    ):
        config = Tabularizer(
            lags=2,
            output_chunk_length=4,
            output_chunk_shift=1,
            multi_models=multi_models,
        )

        assert config.output_chunk_length == 4
        assert config.output_chunk_shift == 1
        assert isinstance(config.strategy, expected_strategy)
        assert config.strategy.pred_dim == expected_pred_dim
        assert config.strategy.feature_lag_offset == expected_offset
        assert config.multi_models is multi_models

    @pytest.mark.parametrize(
        "target,past,future",
        param_product([True, False], [True, False], [True, False]),
    )
    def test_has_lags(self, target, past, future):
        if not target and not past and not future:
            return

        config = Tabularizer(
            lags=2 if target else None,
            lags_past_covariates=2 if past else None,
            lags_future_covariates=(0, 2) if future else None,
        )

        assert config.has_lags("target") is target
        assert config.has_lags("past") is past
        assert config.has_lags("future") is future

    def test_at_least_one_lags_argument(self):
        with pytest.raises(ValueError) as exc:
            Tabularizer()

        assert str(exc.value) == (
            "At least one of `lags`, `lags_past_covariates` or `lags_future_covariates` must be not None."
        )

    def test_unknown_lags_kind(self):
        config = Tabularizer(lags=2)

        with pytest.raises(ValueError) as exc:
            config.lags_for("unknown")

        assert str(exc.value) == "Unknown lags kind: 'unknown'."

    def test_builds_all_variates(self):
        config = Tabularizer(
            lags={"a": [-1], "default_lags": 2},
            lags_past_covariates=2,
            lags_future_covariates=(1, 1),
            output_chunk_length=6,
            output_chunk_shift=2,
        )

        assert config.target.kind == "target"
        assert config.target.is_component_specific
        assert config.target.default == (-2, -1)

        assert config.past.kind == "past"
        assert config.past.shared == (-2, -1)
        assert not config.past.is_component_specific
        assert config.past.default is None

        assert config.future.kind == "future"
        assert config.future.shared == (1, 2)
        assert not config.future.is_component_specific
        assert config.future.default is None

        assert config.output_chunk_length == 6
        assert config.output_chunk_shift == 2

    def test_fit_happens_in_place(self):
        config = Tabularizer(
            lags={"a": [-2, -1], "b": [-3]},
            lags_future_covariates={"f": [0, 1], "default_lags": [2]},
            output_chunk_length=4,
            output_chunk_shift=2,
            multi_models=False,
        )

        fitted = _fit(config, ["a", "b"], future=["f", "g"])

        assert fitted is config
        assert isinstance(config.strategy, LastStepOutputStrategy)
        assert config.output_chunk_length == 4
        assert config.output_chunk_shift == 2

        assert config.is_component_specific("target")
        assert not config.is_component_specific("past")
        assert config.is_component_specific("future")

        assert config.fitted_component_lags("target") == {
            "a": (-2, -1),
            "b": (-3,),
        }
        assert config.fitted_component_lags("future") == {
            "f": (2, 3),
            "g": (4,),
        }
        assert config.extreme_lags("target") == (-3, -1)
        assert config.extreme_lags("future") == (2, 4)

    @pytest.mark.parametrize(
        "lags,expected",
        [
            (2, (-2, -1)),
            ([-2, -1], (-2, -1)),
            ([-1, -2], (-2, -1)),
        ],
    )
    def test_shared_lags(self, lags, expected):
        config = Tabularizer(lags=lags)
        _fit(config, ["a", "b"])

        assert config.fitted_component_lags("target") == {
            "a": (-2, -1),
            "b": (-2, -1),
        }
        assert config.fitted_component_lags("past") is None
        assert config.fitted_component_lags("future") is None
        assert config.is_component_specific("target") is False
        assert config.extreme_lags("target") == expected

    def test_component_lags_are_ordered_like_the_series(self):
        config = Tabularizer(lags={"b": [-1], "a": [-3, -2]})
        _fit(config, ["a", "b"])

        target_lags = config.fitted_component_lags("target")
        assert list(target_lags) == ["a", "b"]
        assert target_lags == {"a": (-3, -2), "b": (-1,)}
        assert config.extreme_lags("target") == (-3, -1)

    def test_default_lags_fill_the_missing_components(self):
        config = Tabularizer(lags={"a": [-1], "default_lags": [-4, -3]})
        _fit(config, ["a", "b", "c"])

        assert config.fitted_component_lags("target") == {
            "a": (-1,),
            "b": (-4, -3),
            "c": (-4, -3),
        }
        assert config.extreme_lags("target") == (-4, -1)

    def test_extreme_lags_with_unused_default(self):
        config = Tabularizer(lags={"a": [-1], "b": [-2], "default_lags": [-5]})
        target_lags = config.lags_for("target")

        # before fit, the extremes include the default, even if no component uses it
        # this is because we don't know whether they will be used or not
        assert config.extreme_lags("target") == (-5, -1)

        _fit(config, ["a", "b"])

        assert config.fitted_component_lags("target") == {
            "a": (-1,),
            "b": (-2,),
        }
        # after fit, the extremes only cover the lags used by the actual components
        assert config.extreme_lags("target") == (-2, -1)
        assert target_lags.extreme_lags == (-2, -1)

    def test_unknown_component(self):
        config = Tabularizer(lags={"unknown": [-1]})

        with pytest.raises(ValueError) as exc:
            _fit(config, ["a"])

        assert str(exc.value) == (
            "The `lags` dictionary specifies lags for components that are not present in "
            "the series : ['unknown']. They must be removed to avoid any ambiguity."
        )

    def test_missing_component_without_default(self):
        config = Tabularizer(lags={"a": [-1]})

        with pytest.raises(ValueError) as exc:
            _fit(config, ["a", "b"])

        assert str(exc.value) == (
            "The `lags` dictionary is missing the lags for the following components present "
            "in the series: ['b']. The key 'default_lags' can be used to provide lags for "
            "all the non-explicitly defined components."
        )

    def test_invalid_lags_with_series(self):
        config = Tabularizer(
            lags={"unknown": [-1]},
            lags_past_covariates={"p1": [-1]},
        )

        with pytest.raises(ValueError) as exc:
            _fit(config, ["target"], ["p1"])

        message = str(exc.value)
        assert "`lags` dictionary specifies lags for components" in message

        with pytest.raises(ValueError) as exc:
            _fit(config, ["unknown"], ["p1", "p2"])

        message = str(exc.value)
        assert "`lags_past_covariates` dictionary is missing the lags" in message

    def test_output_chunk_shift_only_applies_to_future_covariates(self):
        config = Tabularizer(
            lags=2,
            lags_past_covariates=[-2, -1],
            lags_future_covariates={"f1": [0], "f2": [-1], "default_lags": [1]},
            output_chunk_shift=2,
        )
        _fit(config, ["target"], ["past0", "past1"], ["f1", "f2", "f3"])

        assert config.fitted_component_lags("target") == {
            "target": (-2, -1),
        }
        assert config.fitted_component_lags("past") == {
            "past0": (-2, -1),
            "past1": (-2, -1),
        }
        assert config.fitted_component_lags("future") == {
            "f1": (2,),
            "f2": (1,),
            "f3": (3,),
        }
        assert config.extreme_lags("target") == (-2, -1)
        assert config.extreme_lags("past") == (-2, -1)
        assert config.extreme_lags("future") == (1, 3)

    def test_output_chunk_shift_with_shared_future_lags(self):
        config = Tabularizer(
            lags=2,
            lags_future_covariates=[0, 1],
            output_chunk_shift=2,
        )
        _fit(config, ["target"], future=["f1", "f2"])

        assert config.fitted_component_lags("future") == {
            "f1": (2, 3),
            "f2": (2, 3),
        }
        assert config.extreme_lags("future") == (2, 3)

    def test_fit_is_idempotent_and_does_not_mutate_user_inputs(self):
        value = {"a": [-1], "default_lags": [-2]}
        config = Tabularizer(lags=value)

        _fit(config, ["a", "b"])
        first = config.fitted_component_lags("target")
        _fit(config, ["a", "b"])
        second = config.fitted_component_lags("target")

        assert first == second == {"a": (-1,), "b": (-2,)}
        assert config.lags_for("target").component_lags == {"a": (-1,)}
        assert config.lags_for("target").default == (-2,)
        assert value == {"a": [-1], "default_lags": [-2]}

    def test_fitted_per_component_requires_resolution(self):
        config = Tabularizer(lags=2)

        with pytest.raises(ValueError) as exc:
            config.fitted_component_lags("target")

        assert "`Lags` have not been fitted yet" in str(exc.value)

    def test_requires_fit(self):
        config = Tabularizer(lags=2, output_chunk_length=2)

        with pytest.raises(ValueError, match="before accessing `feature_names`"):
            _ = config.feature_names
        with pytest.raises(ValueError, match="before accessing `label_names`"):
            _ = config.label_names
        with pytest.raises(ValueError, match="must be fitted before tabularization"):
            config.create_lagged_data(_ts("a"))

    def test_create_lagged_data_requires_target(self):
        config = Tabularizer(lags=2).fit(_ts("a"))

        with pytest.raises(ValueError, match="must be provided"):
            config.create_lagged_data(None)


class TestTabularizerStepwise:
    @pytest.mark.parametrize(
        "stepwise",
        [True, {"f1": True}, {"f1": False}, {"default_lags": False}],
    )
    def test_stepwise_without_future_lags_raises(self, stepwise):
        with pytest.raises(ValueError, match="requires `lags_future_covariates`"):
            Tabularizer(
                lags=2,
                output_chunk_length=3,
                lags_future_covariates_stepwise=stepwise,
            )

    def test_output_chunk_length_one_is_noop_but_validates_flag_and_keys(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            output_chunk_length=1,
            lags_future_covariates_stepwise=True,
        )
        assert not tab.has_stepwise_future_lags
        assert tab.extreme_lags("future") == (0, 0)

        with pytest.raises(ValueError, match="must be a boolean or a dictionary"):
            Tabularizer(
                lags=2,
                lags_future_covariates=[0],
                output_chunk_length=1,
                lags_future_covariates_stepwise="bad",
            )

        # Unknown dict keys are still validated in fit() even with output_chunk_length=1
        tab_typo = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            output_chunk_length=1,
            lags_future_covariates_stepwise={"typo": False},
        )
        assert not tab_typo.has_stepwise_future_lags
        with pytest.raises(ValueError, match="not present in the series"):
            _fit(tab_typo, ["target"], future=["f1", "f2"])

        # Valid dict key with output_chunk_length=1 fits cleanly and stays no-op
        tab_ok = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            output_chunk_length=1,
            lags_future_covariates_stepwise={"f1": True},
        )
        _fit(tab_ok, ["target"], future=["f1", "f2"])
        assert not tab_ok.has_stepwise_future_lags
        assert tab_ok.extreme_lags("future") == (0, 0)

    def test_direct_strategy_extreme_lags_with_shift_and_unused_default(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates={"f1": [0], "f2": [1], "default_lags": [10]},
            lags_future_covariates_stepwise={"f1": True},
            output_chunk_length=4,
            output_chunk_shift=2,
            multi_models=True,
        )
        assert tab.has_stepwise_future_lags
        # f1 needs min lag 2 (=ocs) at horizon 0 and max lag 5 (=ocl-1+ocs) at horizon 3
        # Pre-fit includes default_lags (10 + shift 2 = 12)
        assert tab.extreme_lags("future") == (2, 12)

        _fit(tab, ["target"], future=["f1", "f2"])
        # Post-fit excludes unused default_lags: f1 -> 2 + 3 = 5, f2 -> 3
        assert tab.extreme_lags("future") == (2, 5)
        assert tab.fitted_component_stepwise == {"f1": True, "f2": False}

    def test_last_step_strategy_shifts_shared_stepwise_lags2(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=4,
            output_chunk_shift=1,
            multi_models=False,
        )
        assert isinstance(tab.strategy, LastStepOutputStrategy)
        assert not tab.has_stepwise_future_lags
        # lag 0 + shift 1 + (ocl - 1 = 3) = 4
        assert tab.extreme_lags("future") == (4, 4)

        _fit(tab, ["target"], future=["f1", "f2"])
        assert not tab.is_component_specific("future")
        # the features are extracted with the lags of the last output chunk step
        assert tab.fitted_component_lags("future") == {"f1": (4,), "f2": (4,)}
        assert tab.fitted_component_stepwise == {"f1": True, "f2": True}
        assert tab.extreme_lags("future") == (4, 4)

    def test_last_step_strategy_shifts_shared_stepwise_lags(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=4,
            output_chunk_shift=1,
            multi_models=False,
        )
        assert isinstance(tab.strategy, LastStepOutputStrategy)
        assert not tab.has_stepwise_future_lags
        # lag 0 + shift 1 + (ocl - 1 = 3) = 4
        assert tab.extreme_lags("future") == (4, 4)

        _fit(tab, ["target"], future=["f1", "f2"])
        assert not tab.is_component_specific("future")
        # the features are extracted with the lags of the last output chunk step
        assert tab.fitted_component_lags("future") == {"f1": (4,), "f2": (4,)}
        assert tab.fitted_component_stepwise == {"f1": True, "f2": True}
        assert tab.extreme_lags("future") == (4, 4)

    def test_last_step_strategy_shifts_stepwise_component_lags(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates={"f1": [0], "f2": [0]},
            lags_future_covariates_stepwise={"f1": True},
            output_chunk_length=4,
            multi_models=False,
        )
        # Never reports per-horizon step-wise under LastStepOutputStrategy
        assert not tab.has_stepwise_future_lags
        # Pre-fit extreme_lags still includes the horizon offset conservatively
        assert tab.extreme_lags("future") == (0, 3)

        _fit(tab, ["target"], future=["f1", "f2"])
        assert not tab.has_stepwise_future_lags
        assert tab.extreme_lags("future") == (0, 3)
        assert tab.fitted_component_lags("future") == {"f1": (3,), "f2": (0,)}
        assert tab.feature_names == [
            "target_target_lag-2",
            "target_target_lag-1",
            "f2_futcov_lag0",
            "f1_futcov_lag3",
        ]

    def test_last_step_strategy_partial_stepwise_on_shared_lags_and_refit(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f1": True},
            output_chunk_length=4,
            multi_models=False,
        )
        assert not tab.has_stepwise_future_lags
        # only the step-wise components are shifted: the lags are component-specific (before and after fit)
        assert tab.is_component_specific("future")
        assert tab.extreme_lags("future") == (0, 3)

        _fit(tab, ["target"], future=["f1", "f2"])
        assert not tab.has_stepwise_future_lags
        assert tab.is_component_specific("future")
        assert tab.fitted_component_lags("future") == {"f1": (3,), "f2": (0,)}
        assert tab.feature_names == [
            "target_target_lag-2",
            "target_target_lag-1",
            "f2_futcov_lag0",
            "f1_futcov_lag3",
        ]

        # Idempotent refit on a series with an additional component
        _fit(tab, ["target"], future=["f1", "f2", "f3"])
        assert tab.fitted_component_lags("future") == {
            "f1": (3,),
            "f2": (0,),
            "f3": (0,),
        }

    def test_last_step_strategy_opt_out_stepwise_on_shared_lags_and_refit(self):
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f1": False, "default_lags": True},
            output_chunk_length=4,
            multi_models=False,
        )
        assert not tab.has_stepwise_future_lags
        # Unfitted stays conservative and assumes at least one component is stepwise
        assert tab.is_component_specific("future")
        assert tab.extreme_lags("future") == (0, 3)

        # Fitted on ["f1"] only: no component is step-wise -> no shift
        _fit(tab, ["target"], future=["f1"])
        assert tab.is_component_specific("future")
        assert tab.extreme_lags("future") == (0, 0)
        assert tab.fitted_component_lags("future") == {"f1": (0,)}

        # Refitted on ["f1", "f2"]: default_lags=True triggers for f2 -> shifts f2
        _fit(tab, ["target"], future=["f1", "f2"])
        assert tab.is_component_specific("future")
        assert tab.extreme_lags("future") == (0, 3)
        assert tab.fitted_component_lags("future") == {"f1": (0,), "f2": (3,)}

    @pytest.mark.parametrize("multi_models", [True, False])
    @pytest.mark.parametrize(
        "stepwise", [True, {"f1": True, "f2": True}, {"default_lags": True}]
    )
    def test_equivalent_stepwise_flags_give_identical_features(
        self, multi_models, stepwise
    ):
        """All components step-wise, as boolean or dictionary flags, gives the same lags and feature names, and
        `is_component_specific` does not change when fitting."""
        ref = Tabularizer(
            lags=2,
            lags_future_covariates=[-2, 0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=4,
            multi_models=multi_models,
        )
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[-2, 0],
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=4,
            multi_models=multi_models,
        )
        is_component_specific = tab.is_component_specific("future")
        for t in [ref, tab]:
            _fit(t, ["target"], future=["f1", "f2"])
        assert tab.is_component_specific("future") == is_component_specific
        assert tab.has_stepwise_future_lags == multi_models
        assert tab.extreme_lags("future") == ref.extreme_lags("future")
        assert tab.fitted_component_lags("future") == ref.fitted_component_lags(
            "future"
        )
        assert tab.feature_names == ref.feature_names
