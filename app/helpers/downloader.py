import os
import threading
from pathlib import Path
from typing import Callable, Optional

import requests
from tqdm import tqdm

from app.helpers.integrity_checker import check_file_integrity

# --- Constants ---
# Use named constants for values that appear in the code. This makes the code
# more readable and easier to modify.
DOWNLOAD_CHUNK_SIZE = 1024 * 64  # Size of download chunks in bytes (64 KiB).
MAX_DOWNLOAD_ATTEMPTS = 3  # Number of retries for a failed download.
REQUEST_TIMEOUT = 10  # Timeout for network requests in seconds.


def download_file(
    model_name: str,
    file_path: str,
    correct_hash: str,
    url: str,
    skip_hash_check: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> bool:
    """
    Downloads a model file from a given URL, verifies its integrity using a hash,
    and handles retries on failure.

    This function is robust: it first checks if a valid file already exists.
    If the download fails, it will retry up to MAX_DOWNLOAD_ATTEMPTS times.
    A progress bar is displayed during the download.

    Args:
        model_name (str): The human-readable name of the model (e.g., "RetinaFace").
        file_path (str): The local path where the file should be saved.
        correct_hash (str): The expected SHA256 hash for integrity verification.
        url (str): The URL from which to download the file.

    Returns:
        bool: True if the file was successfully downloaded and verified, False otherwise.
    """

    # Ensure the destination directory exists. Models grouped under subfolders
    # (e.g. ``model_assets/performrecast_onnx/``) would otherwise fail with a
    # FileNotFoundError on a fresh/portable install where the subfolder has not
    # been created yet (the root cause of broken portable update downloads).
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    # First, check if the file already exists and has the correct integrity.
    # This avoids re-downloading large files unnecessarily.
    if Path(file_path).is_file():
        if skip_hash_check:
            print(
                f"\n[INFO] Skipping '{model_name}': file exists (hash check skipped — optimized models mode)."
            )
            return True
        if not correct_hash or check_file_integrity(file_path, correct_hash):
            print(
                f"\n[INFO] Skipping '{model_name}': file already exists and is valid."
            )
            return True
        else:
            # If the file exists but is corrupt, remove it before downloading again.
            print(
                f"\n[WARN] File '{file_path}' exists but is corrupt. Re-downloading..."
            )
            os.remove(file_path)

    print(f"\n[INFO] Downloading '{model_name}' from {url}")
    part_path = f"{file_path}.part"

    # Use a for loop for a fixed number of retries. It's cleaner than a while loop with a counter.
    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        if cancel_event is not None and cancel_event.is_set():
            print(f"\n[INFO] Download cancelled for '{model_name}'.")
            return False
        try:
            # Using a 'with' statement for the request ensures that the connection
            # is properly closed even if errors occur.
            with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT) as response:
                # Raise an exception for bad status codes (like 404 Not Found or 500 Server Error).
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))
                downloaded_bytes = 0
                if progress_callback is not None:
                    progress_callback(0, total_size)

                # The tqdm progress bar provides a great user experience for long downloads.
                # The 'desc' parameter adds a useful description.
                with tqdm(
                    total=total_size, unit="B", unit_scale=True, desc=model_name
                ) as progress_bar:
                    with open(part_path, "wb") as f:
                        for chunk in response.iter_content(
                            chunk_size=DOWNLOAD_CHUNK_SIZE
                        ):
                            if cancel_event is not None and cancel_event.is_set():
                                print(
                                    f"\n[INFO] Download cancelled mid-transfer for '{model_name}'."
                                )
                                break
                            if chunk:  # filter out keep-alive new chunks
                                f.write(chunk)
                                chunk_len = len(chunk)
                                downloaded_bytes += chunk_len
                                progress_bar.update(chunk_len)
                                if progress_callback is not None:
                                    progress_callback(downloaded_bytes, total_size)

                if cancel_event is not None and cancel_event.is_set():
                    if os.path.exists(part_path):
                        try:
                            os.remove(part_path)
                        except OSError:
                            pass
                    return False

                # After a successful download, verify the file's integrity before moving into place.
                if not correct_hash or check_file_integrity(part_path, correct_hash):
                    os.replace(part_path, file_path)
                    print(
                        f"\n[INFO] Successfully downloaded and verified '{model_name}'."
                    )
                    print(f"[INFO] File saved at: {file_path}")
                    return True  # Exit the function on success.
                else:
                    print(
                        f"\n[WARN] Download complete, but integrity check failed (Attempt {attempt}/{MAX_DOWNLOAD_ATTEMPTS})."
                    )
                    if os.path.exists(part_path):
                        os.remove(
                            part_path
                        )  # Clean up the corrupt file before retrying.

        except (requests.exceptions.RequestException, OSError) as e:
            print(
                f"\n[ERROR] An error occurred during download (Attempt {attempt}/{MAX_DOWNLOAD_ATTEMPTS}): {e}"
            )
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass

        # This message will be shown if the loop continues to the next attempt.
        if attempt < MAX_DOWNLOAD_ATTEMPTS:
            print("[INFO] Retrying...")

    # This message is displayed only if all attempts have failed.
    print(
        f"\n[ERROR] Failed to download '{model_name}' after {MAX_DOWNLOAD_ATTEMPTS} attempts."
    )
    return False
