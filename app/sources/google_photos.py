# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Ingest images from Google Photos via the Photos Library API.

This is optional: it needs a Google Cloud OAuth client, so the local-folder
source is the primary path for demos. The code below is a complete, working
implementation of the OAuth flow and media listing.

Setup (see README):
  1. Enable the Photos Library API in a Google Cloud project.
  2. Create an OAuth 2.0 Client ID (Desktop app) and download it as
     credentials.json.
  3. Point GOOGLE_CREDENTIALS_FILE at that file.
"""

import os
from collections.abc import Iterator

import requests

from app.sources.base import PhotoItem, PhotoSource

# Read-only access to the user's library is all we need.
SCOPES = ["https://www.googleapis.com/auth/photoslibrary.readonly"]
API_BASE = "https://photoslibrary.googleapis.com/v1"


class GooglePhotosSource(PhotoSource):
    def __init__(self, credentials_file: str, token_file: str):
        self.credentials_file = credentials_file
        self.token_file = token_file
        self._creds = None

    def _get_credentials(self):
        """Load saved credentials, refreshing or running the OAuth flow if needed."""
        # Imported here so the app can start even when these packages / files
        # aren't set up (Google Photos being optional).
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        creds = None
        if os.path.exists(self.token_file):
            creds = Credentials.from_authorized_user_file(self.token_file, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not os.path.exists(self.credentials_file):
                    raise FileNotFoundError(
                        f"Google credentials not found at {self.credentials_file}. "
                        "See the README for setup instructions."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_file, SCOPES
                )
                # Prints a URL to visit; only needed once per machine.
                creds = flow.run_local_server(port=0)
            with open(self.token_file, "w") as fh:
                fh.write(creds.to_json())
        return creds

    def iter_items(self) -> Iterator[PhotoItem]:
        creds = self._get_credentials()
        headers = {"Authorization": f"Bearer {creds.token}"}
        next_page = None

        while True:
            params = {"pageSize": 100}
            if next_page:
                params["pageToken"] = next_page

            resp = requests.get(
                f"{API_BASE}/mediaItems", headers=headers, params=params, timeout=30
            )
            resp.raise_for_status()
            data = resp.json()

            for item in data.get("mediaItems", []):
                # Only photos (skip videos).
                if not item.get("mimeType", "").startswith("image/"):
                    continue
                base_url = item["baseUrl"]
                filename = item.get("filename", item["id"] + ".jpg")
                # "=d" asks Google for the full-resolution download.
                yield PhotoItem(
                    ref=item["id"],
                    filename=filename,
                    loader=lambda url=base_url: _download(url),
                )

            next_page = data.get("nextPageToken")
            if not next_page:
                break


def _download(base_url: str) -> bytes:
    resp = requests.get(base_url + "=d", timeout=60)
    resp.raise_for_status()
    return resp.content
