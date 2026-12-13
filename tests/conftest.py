import pytest


@pytest.fixture(autouse=True)
def _own_stop_latch(tmp_path, monkeypatch):
    """No test reads this machine's cell-monitor STOP latch (forgis/monitor/controls.stop()) or another test's."""
    monkeypatch.setenv("FORGIS_STOP_LATCH", str(tmp_path / "stop_latch"))
    return tmp_path / "stop_latch"
