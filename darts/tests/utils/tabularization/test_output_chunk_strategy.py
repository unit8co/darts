import pytest

from darts.utils.data.tabularization.output_chunk import (
    DirectOutputStrategy,
    LastStepOutputStrategy,
    OutputChunkStrategy,
)


class TestDirectOutputStrategy:
    def test_properties(self):
        strategy = DirectOutputStrategy(output_chunk_length=4)

        assert strategy.name == "direct"
        assert strategy.pred_dim == 4
        assert strategy.feature_lag_offset == 0

    @pytest.mark.parametrize(
        "horizon,component,expected",
        [
            (0, 0, 0),
            (0, 2, 2),
            (1, 0, 3),
            (3, 2, 11),
        ],
    )
    def test_estimator_index(self, horizon, component, expected):
        strategy = DirectOutputStrategy(output_chunk_length=4)
        assert (
            strategy.estimator_index(
                horizon=horizon, component=component, n_components=3
            )
            == expected
        )

    @pytest.mark.parametrize(
        "horizon,component,param,expected",
        [
            (0, 0, 2, 2),
            (0, 1, 1, 4),
            (1, 0, 0, 6),
            (3, 1, 1, 22),
        ],
    )
    def test_estimator_index_with_likelihood_params(
        self, horizon, component, param, expected
    ):
        strategy = DirectOutputStrategy(output_chunk_length=4)
        assert (
            strategy.estimator_index(
                horizon=horizon,
                component=component,
                n_components=2,
                param_index=param,
                n_params=3,
            )
            == expected
        )

    def test_invalid_indices(self):
        strategy = DirectOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError):
            strategy.estimator_index(-1, 0, 3)
        with pytest.raises(ValueError):
            strategy.estimator_index(4, 0, 3)
        with pytest.raises(ValueError):
            strategy.estimator_index(0, -1, 3)
        with pytest.raises(ValueError):
            strategy.estimator_index(0, 3, 3)

    @pytest.mark.parametrize("output_chunk_length", [0, -1, 1.5, True])
    def test_invalid_output_chunk_length(self, output_chunk_length):
        with pytest.raises(ValueError):
            DirectOutputStrategy(output_chunk_length)


class TestLastStepOutputStrategy:
    def test_properties(self):
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        assert strategy.name == "last_step"
        assert strategy.pred_dim == 1
        assert strategy.feature_lag_offset == 3

    def test_estimator_index(self):
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        for horizon in range(4):
            for component in range(3):
                assert strategy.estimator_index(horizon, component, 3) == component

    @pytest.mark.parametrize("output_chunk_length", [0, -1, 1.5, True])
    def test_invalid_output_chunk_length(self, output_chunk_length):
        with pytest.raises(ValueError):
            LastStepOutputStrategy(output_chunk_length)

    def test_invalid_indices(self):
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError):
            strategy.estimator_index(-1, 0, 3)
        with pytest.raises(ValueError):
            strategy.estimator_index(4, 0, 3)
        with pytest.raises(ValueError):
            strategy.estimator_index(0, 3, 3)


class TestOutputChunkValidation:
    @pytest.mark.parametrize("horizon", [1.0, True, "0"])
    def test_horizon_must_be_an_integer(self, horizon):
        strategy = DirectOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError, match="`horizon` must be an integer"):
            strategy.estimator_index(horizon, 0, 3)

    @pytest.mark.parametrize("component", [1.0, True, "0"])
    def test_component_must_be_an_integer(self, component):
        strategy = DirectOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError, match="`component` must be an integer"):
            strategy.estimator_index(0, component, 3)

    @pytest.mark.parametrize("n_components", [0, -2])
    def test_n_components_must_be_positive(self, n_components):
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError, match="`n_components` must be a positive"):
            strategy.estimator_index(0, 0, n_components)

    @pytest.mark.parametrize("n_components", [2.0, True, "3"])
    def test_n_components_must_be_an_integer(self, n_components):
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        with pytest.raises(ValueError, match="`n_components` must be a positive"):
            strategy.estimator_index(0, 0, n_components)

    def test_abstract_estimator_index_base_is_a_no_op(self):
        # the abstract base body is never reached through a concrete subclass
        strategy = LastStepOutputStrategy(output_chunk_length=4)

        assert OutputChunkStrategy._estimator_index(strategy, 0, 0, 1) is None

    @pytest.mark.parametrize(
        "strategy_cls, expected",
        [(DirectOutputStrategy, [0, 0, 0, 0]), (LastStepOutputStrategy, [3, 2, 1, 0])],
    )
    def test_feature_row_offset(self, strategy_cls, expected):
        strategy = strategy_cls(output_chunk_length=4)

        assert [strategy.feature_row_offset(h) for h in range(4)] == expected
        for invalid in [-1, 4]:
            with pytest.raises(ValueError, match="`horizon` must be in"):
                strategy.feature_row_offset(invalid)
