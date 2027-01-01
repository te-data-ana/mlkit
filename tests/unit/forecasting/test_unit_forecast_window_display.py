import matplotlib.pyplot as plt
import pytest

import mlkit.forecasting.window_plot as windows


def test_show_requires_interactive_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    fig = plt.figure()
    try:
        monkeypatch.setattr(fig.canvas, "required_interactive_framework", None)
        with pytest.raises(RuntimeError, match="interactive Matplotlib backend"):
            windows.show_validation_windows(
                windows.ValidationWindowPlot(
                    fig, "a", (), windows.FeatureHistory(1, 1), 1, 0, 2, None, False, ()
                )
            )
    finally:
        plt.close(fig)
