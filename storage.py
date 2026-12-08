import os
from urllib.parse import quote

import requests


class StorageError(Exception):
    pass


class EvidenceStorage:

    def __init__(self):

        self.url = os.getenv(
            "SUPABASE_URL", ""
        ).rstrip("/")

        self.secret_key = os.getenv(
            "SUPABASE_SECRET_KEY", ""
        )

        self.bucket = os.getenv(
            "SUPABASE_BUCKET",
            "evidence-images"
        )

        self.enabled = bool(
            self.url and self.secret_key
        )

        if bool(self.url) != bool(self.secret_key):
            raise StorageError(
                "Incomplete cloud storage configuration."
            )

        self.headers = {
            "apikey": self.secret_key
        }

    def _object_url(self, filename, authenticated=False):

        if not filename or filename != os.path.basename(filename):
            raise StorageError("Invalid evidence filename.")

        if "/" in filename or "\\" in filename:
            raise StorageError("Invalid evidence filename.")

        if filename in (".", ".."):
            raise StorageError("Invalid evidence filename.")

        prefix = "authenticated/" if authenticated else ""

        return (
            f"{self.url}/storage/v1/object/"
            f"{prefix}"
            f"{quote(self.bucket, safe='')}/"
            f"{quote(filename, safe='')}"
        )

    def upload_image(self, file_path, filename):

        if not self.enabled:
            raise StorageError(
                "Cloud storage is not configured."
            )

        headers = {
            **self.headers,
            "Content-Type": "image/jpeg",
            "x-upsert": "false"
        }

        try:

            with open(file_path, "rb") as image_file:

                response = requests.post(
                    self._object_url(filename),
                    headers=headers,
                    data=image_file,
                    timeout=(10, 120)
                )

            if not response.ok:
                raise StorageError(
                    f"Image upload failed: HTTP {response.status_code}"
                )

        except (requests.RequestException, OSError) as error:

            raise StorageError(
                "Unable to upload evidence image."
            ) from error

        return filename

    def download_image(self, filename):

        if not self.enabled:
            raise StorageError(
                "Cloud storage is not configured."
            )

        try:

            response = requests.get(
                self._object_url(filename, authenticated=True),
                headers=self.headers,
                timeout=(10, 60)
            )

            if response.status_code == 404:
                return None

            if not response.ok:
                raise StorageError(
                    f"Image download failed: HTTP {response.status_code}"
                )

            return response.content

        except requests.RequestException as error:

            raise StorageError(
                "Unable to download evidence image."
            ) from error

    def delete_image(self, filename):

        if not self.enabled:
            raise StorageError(
                "Cloud storage is not configured."
            )

        self._object_url(filename)

        try:

            response = requests.delete(
                f"{self.url}/storage/v1/object/"
                f"{quote(self.bucket, safe='')}",
                headers=self.headers,
                json={"prefixes": [filename]},
                timeout=(10, 30)
            )

            if not response.ok:
                raise StorageError(
                    f"Image removal failed: HTTP {response.status_code}"
                )

        except requests.RequestException as error:

            raise StorageError(
                "Unable to remove cloud evidence image."
            ) from error