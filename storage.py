import os
import time
import threading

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

        # Temporarily remember missing images

        self.missing_images = {}

        self.cache_duration = 600

        self.cache_lock = threading.Lock()

    # ==========================================
    # GENERATE STORAGE URL
    # ==========================================

    def _object_url(
        self,
        filename,
        authenticated=False
    ):

        if not filename or filename != os.path.basename(filename):

            raise StorageError(
                "Invalid evidence filename."
            )

        if "/" in filename or "\\" in filename:

            raise StorageError(
                "Invalid evidence filename."
            )

        if filename in (".", ".."):

            raise StorageError(
                "Invalid evidence filename."
            )

        prefix = (
            "authenticated/"
            if authenticated
            else ""
        )

        return (
            f"{self.url}/storage/v1/object/"
            f"{prefix}"
            f"{quote(self.bucket, safe='')}/"
            f"{quote(filename, safe='')}"
        )

    # ==========================================
    # CHECK MISSING IMAGE CACHE
    # ==========================================

    def _is_cached_missing(self, filename):

        with self.cache_lock:

            expires_at = self.missing_images.get(
                filename
            )

            if expires_at is None:

                return False

            if time.monotonic() < expires_at:

                return True

            self.missing_images.pop(
                filename,
                None
            )

            return False

    # ==========================================
    # CACHE MISSING IMAGE
    # ==========================================

    def _cache_missing(self, filename):

        with self.cache_lock:

            if len(self.missing_images) >= 5000:

                self.missing_images.clear()

            self.missing_images[filename] = (
                time.monotonic()
                + self.cache_duration
            )

    # ==========================================
    # REMOVE IMAGE FROM CACHE
    # ==========================================

    def _clear_missing(self, filename):

        with self.cache_lock:

            self.missing_images.pop(
                filename,
                None
            )

    # ==========================================
    # IDENTIFY MISSING CLOUD OBJECTS
    # ==========================================

    @staticmethod
    def _is_missing_response(response):

        if response.status_code not in (400, 404):

            return False

        try:

            details = response.json()

        except ValueError:

            return False

        if not isinstance(details, dict):

            return False

        error_code = str(
            details.get("error", "")
        ).strip().lower()

        message = str(
            details.get("message", "")
        ).strip().lower()

        status_code = str(
            details.get("statusCode", "")
        )

        code = str(
            details.get("code", "")
        ).strip().lower()

        if code == "nosuchkey":

            return True

        if message in (
            "object not found",
            "the object was not found",
            "the specified key does not exist"
        ):

            return True

        if (
            status_code == "404"
            and error_code == "not found"
            and "object" in message
        ):

            return True

        return False

    # ==========================================
    # UPLOAD EVIDENCE IMAGE
    # ==========================================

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
                    f"Image upload failed: "
                    f"HTTP {response.status_code}"
                )

        except (requests.RequestException, OSError) as error:

            raise StorageError(
                "Unable to upload evidence image."
            ) from error

        # The image now exists in cloud storage

        self._clear_missing(filename)

        return filename

    # ==========================================
    # DOWNLOAD EVIDENCE IMAGE
    # ==========================================

    def download_image(self, filename):

        if not self.enabled:

            raise StorageError(
                "Cloud storage is not configured."
            )

        object_url = self._object_url(
            filename,
            authenticated=True
        )

        # Avoid repeated requests for missing images

        if self._is_cached_missing(filename):

            return None

        try:

            response = requests.get(
                object_url,
                headers=self.headers,
                timeout=(5, 15)
            )

            # Handle confirmed missing images

            if self._is_missing_response(response):

                self._cache_missing(filename)

                return None

            # Other errors must not be ignored

            if not response.ok:

                raise StorageError(
                    f"Image download failed: "
                    f"HTTP {response.status_code}"
                )

            self._clear_missing(filename)

            return response.content

        except requests.RequestException as error:

            raise StorageError(
                "Unable to download evidence image."
            ) from error

    # ==========================================
    # DELETE EVIDENCE IMAGE
    # ==========================================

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
                json={
                    "prefixes": [filename]
                },
                timeout=(10, 30)
            )

            if not response.ok:

                raise StorageError(
                    f"Image removal failed: "
                    f"HTTP {response.status_code}"
                )

            self._cache_missing(filename)

        except requests.RequestException as error:

            raise StorageError(
                "Unable to remove cloud evidence image."
            ) from error