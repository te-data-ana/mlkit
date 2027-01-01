import matplotlib.pyplot as plt
import pytest

from mlkit.forecasting import window_plot


def test_show_validation_windows_requires_interactive_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig = plt.figure()
    try:
        monkeypatch.setattr(fig.canvas, "required_interactive_framework", None)
        with pytest.raises(RuntimeError, match="interactive Matplotlib backend"):
            window_plot.show_validation_windows(
                window_plot.ValidationWindowPlot(
                    figure=fig,
                    series="a",
                    windows=(),
                    feature_history=window_plot.FeatureHistory(1, 1),
                    configured_min_history=1,
                    available_history=0,
                    required_training_history=2,
                    required_tuning_history=None,
                    hypothetical_horizon=False,
                    issues=(),
                )
            )
    finally:
        plt.close(fig)
