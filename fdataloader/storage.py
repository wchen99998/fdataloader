from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "gs" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Expected a gs://bucket/object URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def _cache_path(uri: str, cache_dir: str | os.PathLike[str]) -> Path:
    bucket, blob = _parse_gcs_uri(uri)
    return Path(cache_dir) / bucket / blob


def materialize_gcs(
    uri: str,
    cache_dir: str | os.PathLike[str],
    *,
    service_account_json: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
    poll_seconds: float = 1.0,
) -> Path:
    """Download a GCS object into a local cache as one unchanged file.

    This is deliberately not a sharding/preprocessing step. It exists because the
    standard HDF5 library expects seekable POSIX-style access and performs poorly
    when wrapped around object-storage streams.
    """

    destination = _cache_path(uri, cache_dir)
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    tmp_path = destination.with_suffix(destination.suffix + f".tmp.{os.getpid()}")

    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            break
        except FileExistsError:
            if destination.exists() and not overwrite:
                return destination
            time.sleep(poll_seconds)

    try:
        if destination.exists() and not overwrite:
            return destination
        if tmp_path.exists():
            tmp_path.unlink()
        _download_gcs(uri, tmp_path, service_account_json=service_account_json)
        tmp_path.replace(destination)
        return destination
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _download_gcs(
    uri: str,
    destination: Path,
    *,
    service_account_json: str | os.PathLike[str] | None,
) -> None:
    try:
        from google.cloud import storage  # type: ignore
        from google.oauth2 import service_account  # type: ignore
    except Exception:
        _download_gcs_with_cli(
            uri,
            destination,
            service_account_json=service_account_json,
        )
        return

    bucket_name, blob_name = _parse_gcs_uri(uri)
    if service_account_json is not None:
        credentials = service_account.Credentials.from_service_account_file(
            str(service_account_json)
        )
        client = storage.Client(credentials=credentials, project=credentials.project_id)
    else:
        client = storage.Client()

    blob = client.bucket(bucket_name).blob(blob_name)
    blob.download_to_filename(str(destination))


def _download_gcs_with_cli(
    uri: str,
    destination: Path,
    *,
    service_account_json: str | os.PathLike[str] | None,
) -> None:
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise RuntimeError(
            "google-cloud-storage is not installed and gcloud was not found; "
            "install fdataloader[gcs] or provide a local HDF5 path"
        )

    env = os.environ.copy()
    config_dir = destination.parent / ".gcloud-config"
    if service_account_json is not None:
        config_dir.mkdir(parents=True, exist_ok=True)
        env["CLOUDSDK_CONFIG"] = str(config_dir)
        subprocess.run(
            [
                gcloud,
                "auth",
                "activate-service-account",
                f"--key-file={service_account_json}",
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )

    subprocess.run(
        [gcloud, "storage", "cp", uri, str(destination)],
        check=True,
        env=env,
    )

