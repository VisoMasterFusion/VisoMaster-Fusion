import os
import sys
import argparse
import traceback
from datetime import datetime
from pathlib import Path

# --- PyTorch VRAM Optimization ---
# MUST be set BEFORE importing torch (which occurs during _run_app).
# Instructs the caching allocator to release unused memory segments back to the CUDA driver.
# Dropped 'max_split_size_mb:128' to prevent heavy cudaMalloc/cudaFree churn and implicit
# device synchronizations when allocating large frame tensors (e.g., 4K, VR180).
# Left overridable so other values can be A/B'd against peak VRAM without a
# rebuild, e.g. PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512,garbage_collection_threshold:0.8"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")


def _write_crash_log(exc: BaseException) -> Path:
    """Persist a full traceback to disk so the diagnostic survives even if the
    console window closes before the user can copy it.

    Returns the path of the written log so the caller can print it.
    """
    log_dir = Path(__file__).resolve().parent / "crash_logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"crash_{stamp}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"VisoMaster crash report — {datetime.now().isoformat()}\n")
        f.write("=" * 70 + "\n")
        try:
            import platform

            f.write(f"Python:   {sys.version}\n")
            f.write(f"Platform: {platform.platform()}\n")
        except Exception:
            pass
        f.write("=" * 70 + "\n\n")
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=f)
    return log_path


def _run_app() -> None:
    """Boot the Qt app. Imports are inside the function so any startup error is
    captured by the outer try/except (otherwise a top-level import error would
    bypass the crash-log writer)."""
    import torch

    torch.set_grad_enabled(False)

    from app.ui import main_ui
    from PySide6 import QtWidgets

    import qdarktheme
    from app.ui.core.proxy_style import ProxyStyle

    parser = argparse.ArgumentParser(description="VisoMaster")
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="CUDA GPU device ID to use (default: 0)",
    )
    args, remaining = parser.parse_known_args()

    app = QtWidgets.QApplication([sys.argv[0], *remaining])
    proxy_style = ProxyStyle()
    app._proxy_style = proxy_style
    app.setStyle(proxy_style)
    qss_path = Path(__file__).resolve().parent / "app/ui/styles/true_dark_styles.qss"
    with open(qss_path, "r", encoding="utf-8") as f:
        _style = f.read()
        _style = (
            qdarktheme.load_stylesheet(
                theme="dark", custom_colors={"primary": "#4090a3"}
            )
            + "\n"
            + _style
        )
        app.setStyleSheet(_style)
    window = main_ui.MainWindow(gpu_id=args.gpu_id)
    from app.ui.widgets.actions import frame_step_actions, screenshot_actions

    frame_step_actions.add_frame_step_controls(window)
    screenshot_actions.add_screenshot_controls(window)
    if not window.isVisible():
        window.show()
    app.exec()


if __name__ == "__main__":
    try:
        _run_app()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        log_path: Path | str
        try:
            log_path = _write_crash_log(e)
        except Exception as log_err:
            log_path = f"<failed to write crash log: {log_err}>"
        print("\n" + "=" * 70)
        print("[FATAL] VisoMaster crashed.")
        print("  Crash log written to:")
        print(f"    {log_path}")
        print(f"  Error: {e}")
        print("=" * 70)
        print("\nFull traceback:")
        traceback.print_exc()
        sys.exit(1)
