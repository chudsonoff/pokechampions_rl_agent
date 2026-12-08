"""Polite downloads: on-disk cache, minimum spacing between requests, and a manifest.

Shared by every data source. Requests carry only the headers given by the caller;
never put personal details (name, email, account handles) in them.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class CachedFetcher:
    """GETs JSON through a cache under ``raw_dir/source``, at most one request per
    ``min_interval_s``. Each new download is appended to ``raw_dir/manifest.jsonl``."""

    def __init__(
        self,
        raw_dir: Path,
        source: str,
        headers: dict[str, str],
        min_interval_s: float = 1.5,
        refresh: bool = False,
    ) -> None:
        self.raw_dir = raw_dir
        self.source = source
        self.headers = headers
        self.min_interval_s = min_interval_s
        self.refresh = refresh
        self.requests_made = 0
        self._last_request = 0.0

    def get_json(self, url: str, cache_path: str) -> Any:
        """Return the JSON at ``url``, cached at ``raw_dir/source/cache_path``."""
        path = self.raw_dir / self.source / cache_path
        if path.exists() and not self.refresh:
            return json.loads(path.read_text("utf-8"))

        wait = self._last_request + self.min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(url, headers=self.headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
        self._last_request = time.monotonic()
        self.requests_made += 1

        payload = json.loads(body)  # fail before caching anything that is not JSON
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        entry = {
            "source": self.source,
            "url": url,
            "path": path.relative_to(self.raw_dir).as_posix(),
            "fetched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        with (self.raw_dir / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(entry) + "\n")
        return payload
