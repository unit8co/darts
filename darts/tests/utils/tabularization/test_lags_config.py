import numpy as np
import pytest

from darts import TimeSeries
from darts.utils.data.tabularization.lags import Lags


def _build_series(columns: list[str]) -> TimeSeries:
    return TimeSeries.from_values(np.zeros((1, len(columns))), columns=columns)


class TestLags:
    @pytest.mark.parametrize(
        "value,kind,expected",
        [
            (3, "target", (-3, -2, -1)),
            ([-1, -3, -2], "target", (-3, -2, -1)),
            (2, "past", (-2, -1)),
            ([-4, -1], "past", (-4, -1)),
            ((3, 5), "future", tuple(range(-3, 5))),
            ([-1, 0, 3], "future", (-1, 0, 3)),
            ({"default_lags": 2}, "target", (-2, -1)),
            ({"default_lags": [-1, 0]}, "future", (-1, 0)),
        ],
    )
    def test_shared_lags(self, value, kind, expected):
        lags = Lags(value, kind=kind)

        assert lags.kind == kind
        assert not lags.is_component_specific
        assert lags.shared == expected
        assert lags.component_lags == {}
        assert lags.default is None
        assert lags.extreme_lags == (expected[0], expected[-1])

    @pytest.mark.parametrize(
        "value,kind,per_component,default",
        [
            (
                {"a": [-4, -2], "b": [-5, -3]},
                "target",
                {"a": (-4, -2), "b": (-5, -3)},
                None,
            ),
            (
                {"a": 2, "b": 1},
                "past",
                {"a": (-2, -1), "b": (-1,)},
                None,
            ),
            (
                {"a": (1, 2), "b": [-1, 0, 2]},
                "future",
                {"a": (-1, 0, 1), "b": (-1, 0, 2)},
                None,
            ),
            (
                {"a": [-1], "default_lags": [-3, -2]},
                "target",
                {"a": (-1,)},
                (-3, -2),
            ),
            (
                {"a": [0], "default_lags": [-1]},
                "future",
                {"a": (0,)},
                (-1,),
            ),
        ],
    )
    def test_component_lags(self, value, kind, per_component, default):
        lags = Lags(value, kind=kind)

        assert lags.kind == kind
        assert lags.is_component_specific
        assert lags.shared is None
        assert lags.component_lags == per_component
        assert lags.default == default

    def test_input_dictionary_is_copied(self):
        value = {"a": [-2, -1]}
        lags = Lags(value, kind="target")

        value["a"].append(-3)
        value["b"] = [-4]

        assert lags.component_lags == {"a": (-2, -1)}

    @pytest.mark.parametrize(
        "value,kind,message",
        [
            (
                "bad",
                "target",
                "`lags` - `shared_lags`: must be either a strictly positive integer or a "
                "list. Given : <class 'str'>.",
            ),
            (
                [1],
                "target",
                "`lags` - `shared_lags`: list must contain only strictly negative "
                "integers. Given: [1].",
            ),
            (
                [-1.5],
                "target",
                "`lags` - `shared_lags`: list must contain only strictly negative "
                "integers. Given: [-1.5].",
            ),
            (
                [0],
                "target",
                "`lags` - `shared_lags`: list must contain only strictly negative "
                "integers. Given: [0].",
            ),
            (
                False,
                "past",
                "`lags_past_covariates` - `shared_lags`: integer must be strictly "
                "positive . Given: False.",
            ),
            (
                {},
                "target",
                "When passed as a dictionary, `lags` must contain at least one key.",
            ),
            (
                {"default_lags": "bad"},
                "target",
                "`lags` - `default_lags`: must be either a strictly positive integer or a "
                "list. Given : <class 'str'>.",
            ),
            (
                1,
                "future",
                "`lags_future_covariates` - `shared_lags`: must be either a tuple or a "
                "list. Given : <class 'int'>.",
            ),
            (
                (1, -3),
                "future",
                "`lags_future_covariates` - `shared_lags`: tuple must contain positive "
                "integers. Given: (1, -3).",
            ),
            (
                (1, 2, 3),
                "future",
                "`lags_future_covariates` - `shared_lags`: tuple must be of length 2, and "
                "must contain two integers.",
            ),
            (
                (1, True),
                "future",
                "`lags_future_covariates` - `shared_lags`: tuple must contain integers, "
                "not bool.",
            ),
            (
                (1, 1.0),
                "future",
                "`lags_future_covariates` - `shared_lags`: tuple must be of length 2, and "
                "must contain two integers.",
            ),
            (
                (0, 0),
                "future",
                "`lags_future_covariates` - `shared_lags`: tuple cannot be (0, 0) as it "
                "corresponds to an empty list of lags.",
            ),
            (
                [True],
                "future",
                "`lags_future_covariates` - `shared_lags`: list must contain only "
                "integers. Given: [True].",
            ),
            (
                {"f": 1},
                "future",
                "`lags_future_covariates` - `f`: must be either a tuple or a list. "
                "Given : <class 'int'>.",
            ),
            (
                [],
                "target",
                "`lags` - `shared_lags`: list must contain at least one lag.",
            ),
            (
                {"a": []},
                "target",
                "`lags` - `a`: list must contain at least one lag.",
            ),
            (
                [],
                "future",
                "`lags_future_covariates` - `shared_lags`: list must contain at "
                "least one lag.",
            ),
            (
                {"f": []},
                "future",
                "`lags_future_covariates` - `f`: list must contain at least one lag.",
            ),
        ],
    )
    def test_invalid_lags(self, value, kind, message):
        with pytest.raises(ValueError) as exc:
            Lags(value, kind=kind)

        assert str(exc.value) == message

    def test_invalid_kind(self):
        with pytest.raises(ValueError) as exc:
            Lags(2, kind="unknown")

        assert str(exc.value) == "Unknown lags kind: 'unknown'."

    def test_shift(self):
        shared = Lags([-1, 0, 1], kind="future", shift=2)
        assert shared.shared == (1, 2, 3)
        assert shared.extreme_lags == (1, 3)

        component = Lags({"a": [-1, 0], "default_lags": [1]}, kind="future", shift=3)
        assert component.component_lags == {"a": (2, 3)}
        assert component.default == (4,)
        assert component.extreme_lags == (2, 4)

        # the fitted lags are shifted as well
        component.fit(_build_series(["a", "b"]))
        assert component.fitted_component_lags == {"a": (2, 3), "b": (4,)}
        assert component.extreme_lags == (2, 4)

    def test_extreme_lags_before_and_after_resolution(self):
        lags = Lags({"a": [-2, -1], "b": [-3], "default_lags": [-5]}, kind="target")

        # before fit, the declared extremes include the default
        assert lags.extreme_lags == (-5, -1)

        # after fit, the extremes only cover the lags used by the actual components
        lags.fit(_build_series(["a", "b"]))
        assert lags.extreme_lags == (-3, -1)

        # refitting on a series where the default is used brings it back
        lags.fit(_build_series(["a", "b", "c"]))
        assert lags.extreme_lags == (-5, -1)

    def test_shared_extreme_lags_do_not_need_fit(self):
        lags = Lags([-4, -2], kind="target")

        assert lags.extreme_lags == (-4, -2)

    def test_fitted_per_component_requires_fit(self):
        lags = Lags(2, kind="target")

        with pytest.raises(ValueError) as exc:
            lags.fitted_component_lags

        assert "`Lags` have not been fitted yet" in str(exc.value)

    def test_fit_is_idempotent_and_refits(self):
        lags = Lags({"a": [-1], "default_lags": [-2]}, kind="target")

        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_lags == {"a": (-1,), "b": (-2,)}

        lags.fit(_build_series(["a"]))
        assert lags.fitted_component_lags == {"a": (-1,)}

        lags.fit(_build_series(["a", "b", "c"]))
        assert lags.fitted_component_lags == {
            "a": (-1,),
            "b": (-2,),
            "c": (-2,),
        }

    def test_failed_fitting_keeps_the_previous_resolution(self):
        lags = Lags({"a": [-1]}, kind="target")
        lags.fit(_build_series(["a"]))

        with pytest.raises(ValueError):
            lags.fit(_build_series(["a", "b"]))

        assert lags.fitted_component_lags == {"a": (-1,)}

    def test_failed_first_resolution_stays_unfitted(self):
        lags = Lags({"a": [-1]}, kind="target")

        with pytest.raises(ValueError):
            lags.fit(_build_series(["b"]))

        with pytest.raises(ValueError):
            lags.fitted_component_lags


class TestLagsStepwise:
    @pytest.mark.parametrize("kind", ["target", "past"])
    def test_stepwise_only_supported_for_future(self, kind):
        with pytest.raises(ValueError, match="only supported for future covariates"):
            Lags(2, kind=kind, stepwise=True)

        with pytest.raises(ValueError, match="only supported for future covariates"):
            Lags(2, kind=kind, stepwise={"a": False})

    @pytest.mark.parametrize(
        "stepwise,match",
        [
            ("yes", "must be a boolean or a dictionary"),
            (1, "must be a boolean or a dictionary"),
            ({}, "must contain at least one key"),
            (
                {"a": "yes"},
                "`lags_future_covariates_stepwise` - `a`: must be a boolean",
            ),
            (
                {"a": 1},
                "`lags_future_covariates_stepwise` - `a`: must be a boolean",
            ),
        ],
    )
    def test_invalid_stepwise_values(self, stepwise, match):
        with pytest.raises(ValueError, match=match):
            Lags([0], kind="future", stepwise=stepwise)

    @pytest.mark.parametrize("stepwise", [False, {"default_lags": False}])
    def test_shared_false_stepwise_collapses(self, stepwise):
        lags = Lags([0, 1], kind="future", stepwise=stepwise)

        assert not lags.has_stepwise
        assert lags.stepwise_shared is False
        assert lags.stepwise_component == {}
        assert lags.stepwise_default is False

    def test_default_only_true_collapses_to_shared(self):
        lags = Lags([0], kind="future", stepwise={"default_lags": True})

        assert lags.has_stepwise
        assert lags.stepwise_shared is True
        assert lags.stepwise_component == {}

    def test_all_false_component_dict_preserves_keys_for_validation(self):
        lags = Lags([0], kind="future", stepwise={"zzz": False})

        assert not lags.has_stepwise
        assert lags.stepwise_shared is None
        assert lags.stepwise_component == {"zzz": False}

        # Symmetric validation: unknown key with False still raises in fit()
        with pytest.raises(ValueError, match="not present in the series"):
            lags.fit(_build_series(["a", "b"]))

        # Valid key with False passes cleanly; omitted components default to False
        lags_valid = Lags([0], kind="future", stepwise={"a": False})
        lags_valid.fit(_build_series(["a", "b"]))
        assert lags_valid.fitted_component_stepwise == {"a": False, "b": False}
        assert not lags_valid.has_stepwise

    def test_partial_stepwise_dict_defaults_omitted_components_to_false(self):
        lags = Lags([0, 1], kind="future", stepwise={"a": True})
        assert not lags.is_component_specific
        assert lags.has_stepwise

        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_lags == {"a": (0, 1), "b": (0, 1)}
        assert lags.fitted_component_stepwise == {"a": True, "b": False}
        assert lags.has_stepwise

        # Refit with an extra component (e.g. an encoder) -> defaults to False
        lags.fit(_build_series(["a", "b", "darts_enc_fc_pos_relative"]))
        assert lags.fitted_component_stepwise == {
            "a": True,
            "b": False,
            "darts_enc_fc_pos_relative": False,
        }

    def test_opt_out_stepwise_dict_with_default_lags_true(self):
        lags = Lags(
            [0],
            kind="future",
            stepwise={"a": False, "default_lags": True},
        )
        assert lags.has_stepwise

        # When every fitted component overrides default_lags=True to False
        lags.fit(_build_series(["a"]))
        assert lags.fitted_component_stepwise == {"a": False}
        assert not lags.has_stepwise

        # Refit adding another component -> default_lags=True activates
        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_stepwise == {"a": False, "b": True}
        assert lags.has_stepwise

    @pytest.mark.parametrize("flag_value", [True, False])
    def test_fit_rejects_unknown_stepwise_component_atomically(self, flag_value):
        lags = Lags([0], kind="future", stepwise={"unknown": flag_value})
        with pytest.raises(ValueError, match="not present in the series"):
            lags.fit(_build_series(["a"]))

        # Failed fit leaves unfitted state untouched
        with pytest.raises(ValueError, match="have not been fitted yet"):
            _ = lags.fitted_component_stepwise
        with pytest.raises(ValueError, match="have not been fitted yet"):
            _ = lags.fitted_component_lags

    def test_extreme_lags_with_horizons_pre_and_post_fit(self):
        def parse(lags, stepwise, max_horizon):
            return Lags(
                lags,
                kind="future",
                stepwise=stepwise,
                horizons=range(max_horizon + 1),
            )

        # a max 2 + 2 = 4 < b: 5 -> (0, 5); a max 2 + 5 = 7 > b: 5 -> (0, 7)
        lags_spec = {"a": [0, 2], "b": [5], "default_lags": [1]}
        for max_horizon, expected in [(0, (0, 5)), (2, (0, 5)), (5, (0, 7))]:
            lags = parse(lags_spec, {"a": True}, max_horizon)
            assert lags.extreme_lags == expected
            # fitted on ["a", "b"] (default_lags unused)
            lags.fit(_build_series(["a", "b"]))
            assert lags.extreme_lags == expected

        # Unused default_lags holds the largest lag: counts pre-fit, excluded post-fit
        lags_default = parse({"a": [0], "default_lags": [10]}, {"a": True}, 3)
        assert lags_default.extreme_lags == (0, 10)
        lags_default.fit(_build_series(["a"]))
        assert lags_default.extreme_lags == (0, 3)

        # Opt-out default_lags=True unused after fit -> no horizon offset post-fit
        lags_opt_out = parse([0], {"a": False, "default_lags": True}, 3)
        assert lags_opt_out.extreme_lags == (0, 3)
        lags_opt_out.fit(_build_series(["a"]))
        assert lags_opt_out.extreme_lags == (0, 0)

    def test_base_horizon_lags(self):
        """The features are extracted with the lags at the first horizon: step-wise components are shifted."""
        lags = Lags(
            [-1, 0],
            kind="future",
            stepwise={"a": True},
            horizons=range(3, 4),
        )
        assert lags.is_component_specific
        assert lags.extreme_lags == (-1, 3)

        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_lags == {"a": (2, 3), "b": (-1, 0)}
        assert lags.fitted_component_stepwise == {"a": True, "b": False}
        assert lags.extreme_lags == (-1, 3)
        with pytest.raises(ValueError, match="component-specific"):
            _ = lags.fitted_shared_lags

        # uniform flags keep shared lags
        lags = Lags([-1, 0], kind="future", stepwise=True, horizons=range(3, 4))
        assert not lags.is_component_specific
        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_shared_lags == (2, 3)
        assert lags.extreme_lags == (2, 3)

        # the first horizon of multiple horizons is the base
        lags = Lags([-1, 0], kind="future", stepwise=True, horizons=range(4))
        assert not lags.is_component_specific
        lags.fit(_build_series(["a"]))
        assert lags.fitted_shared_lags == (-1, 0)
        assert lags.extreme_lags == (-1, 3)

    def test_shift_with_stepwise_and_horizons(self):
        lags = Lags(
            {"a": [0], "b": [1]},
            kind="future",
            stepwise={"a": True},
            horizons=range(2),
            shift=2,
        )
        assert lags.component_lags == {"a": (2,), "b": (3,)}
        assert lags.stepwise_component == {"a": True}
        assert lags.horizons == range(2)
        assert lags.has_stepwise
        # step-wise component `a` reads lag 2 + 1 for horizon 1
        assert lags.extreme_lags == (2, 3)

        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_lags == {"a": (2,), "b": (3,)}
        assert lags.fitted_component_stepwise == {"a": True, "b": False}
        assert lags.extreme_lags == (2, 3)

        # with the last-step strategy, the step-wise lags of the base horizon are shifted as well
        lags = Lags(
            {"a": [0], "b": [1]},
            kind="future",
            stepwise={"a": True},
            horizons=range(2, 3),
            shift=2,
        )
        lags.fit(_build_series(["a", "b"]))
        assert lags.fitted_component_lags == {"a": (4,), "b": (3,)}
        assert lags.extreme_lags == (3, 4)
