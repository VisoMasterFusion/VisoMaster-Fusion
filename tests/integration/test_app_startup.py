"""Start the real application window in an isolated process (macOS CI / opt-in).

Unit tests replace PySide6 with mocks, so nothing else notices when a platform
cannot construct the UI or when the default provider cannot run a real model.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

SCRIPT = """
import os
import torch
torch.set_grad_enabled(False)
from PySide6 import QtWidgets
app = QtWidgets.QApplication([])
from app.ui import main_ui
main_ui.MainWindow.load_last_workspace = lambda self: None
window = main_ui.MainWindow(gpu_id=0)
window.show()
app.processEvents()
mp = window.models_processor
print("PROVIDER", mp.provider_name, "MEMORY", mp.get_gpu_memory())
if os.path.isfile(mp.models_path["Inswapper128"]):
    fw = window.function_worker
    image = torch.rand(1, 3, 128, 128).contiguous()
    latent = torch.nn.functional.normalize(torch.rand(1, 512)).contiguous()
    output = torch.zeros(1, 3, 128, 128).contiguous()
    fw.run_inswapper(image, latent, output)
    assert output.abs().sum() > 0, "swapper produced nothing"
    frame = (torch.rand(3, 480, 640) * 255).byte()
    fw.run_detect(frame, "RetinaFace", max_num=1, score=0.5)
    # The VR face editor / 640px detector option passes a different size.
    fw.run_detect(frame, "RetinaFace", max_num=1, score=0.5, input_size=(640, 640))
    print("PROVIDERS", mp.models["Inswapper128"].get_providers())
    print("INFERENCE OK")
print("STARTUP OK", flush=True)
os._exit(0)
"""


@pytest.mark.skipif(
    sys.platform != "darwin" and os.environ.get("VISOMASTER_RUN_STARTUP_TEST") != "1",
    reason="macOS startup smoke test (set VISOMASTER_RUN_STARTUP_TEST=1 to run elsewhere)",
)
@pytest.mark.skipif(
    any(
        importlib.util.find_spec(m) is None
        for m in ("PySide6", "qdarktheme", "pyqttoast", "pyvirtualcam")
    ),
    reason="full application requirements not installed",
)
def test_app_starts():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    print(result.stdout[-4000:])
    assert "STARTUP OK" in result.stdout, result.stdout[-3000:] + result.stderr[-3000:]
    assert "[ERROR]" not in result.stdout
