import os
import tempfile

# the cell monitor's STOP touches a latch a live bench run on this computer halts on: never the real one from tests
os.environ.setdefault("FORGIS_STOP_LATCH", os.path.join(tempfile.mkdtemp(prefix="forgis-test-"), "stop_latch"))
os.environ.setdefault("FORGIS_RUN_STATUS", os.path.join(tempfile.mkdtemp(prefix="forgis-test-"), "run_status.json"))
