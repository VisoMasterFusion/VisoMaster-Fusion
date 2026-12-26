import sys
from pathlib import Path
from app.helpers.downloader import download_file
from app.helpers.multipart_zip_downloader import download_multipart_zip_model
from app.processors.models_data import models_list

# When USE_OPTIMIZED_MODELS=true is set in portable.cfg (written by the
# launcher after running "Optimize Models (onnxsim)"), skip the hash check
# for existing files so optimized models are not re-downloaded.
_cfg_path = Path(__file__).resolve().parent.parent / "portable.cfg"
_skip_hash = False
if _cfg_path.is_file():
    for _line in _cfg_path.read_text(encoding="utf-8").splitlines():
        if _line.strip().upper() == "USE_OPTIMIZED_MODELS=TRUE":
            _skip_hash = True
            break


def main() -> int:
    failed_models: list[str] = []
    for model_data in models_list:
        if model_data.get("optional"):
            continue
        if model_data.get("multipart_zip"):
            ok = download_multipart_zip_model(model_data, skip_hash_check=_skip_hash)
        else:
            ok = download_file(
                model_data["model_name"],
                model_data["local_path"],
                model_data["hash"],
                model_data["url"],
                skip_hash_check=_skip_hash,
            )
        if not ok:
            failed_models.append(model_data["model_name"])

    if failed_models:
        print(
            f"\n[ERROR] Failed to download {len(failed_models)} model(s): "
            f"{', '.join(failed_models)}"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
