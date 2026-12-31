import sys
from app.helpers.downloader import download_file
from app.helpers.multipart_zip_downloader import download_multipart_zip_model
from app.processors.models_data import models_list


def main() -> int:
    failed_models: list[str] = []
    for model_data in models_list:
        if model_data.get("multipart_zip"):
            ok = download_multipart_zip_model(model_data)
        else:
            ok = download_file(
                model_data["model_name"],
                model_data["local_path"],
                model_data["hash"],
                model_data["url"],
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
