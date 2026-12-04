"""
Read-only S3 reader for saved analyses, scoreboard metadata, and holdings.
Never writes to or modifies the existing S3 bucket.
"""

import json
import os
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

ANALYSIS_ID_RE = re.compile(r"^[0-9a-f]{64}$")
RESULTS_DIR = "backtest-results"
# Saved results that are not analyses (src/saved_analyses.NOT_ANALYSES)
NOT_ANALYSES = ("cohort", "ranked")
# The scoreboard reads at most the newest MAX_LISTED results' metadata, HEAD_WORKERS at a
# time, and at most once per SCORES_CACHE_SECONDS (as the Streamlit app does)
MAX_LISTED = 1000
HEAD_WORKERS = 16
SCORES_CACHE_SECONDS = 60.0
SCORES_VERSION = 1
FIRST_SAVED_FIELD = "first-saved"
# Saved analyses a container keeps after reading them. A saved analysis never changes (its
# ID is a hash of its inputs), so this is a cache, not state: every container answers alike.
ANALYSIS_CACHE_SIZE = 8


class SavedAnalysisNotFoundError(ValueError):
    """Raised when an analysis ID is invalid or cannot be read from S3."""


class SavedAnalysisListError(RuntimeError):
    """Raised when the saved results cannot be listed in S3."""


def decode_scores(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """The scores saved in S3 metadata (src/analysis_scores.py), or None when absent or unreadable."""
    if not text:
        return None
    try:
        scores = json.loads(text)
    except ValueError:
        return None
    if not isinstance(scores, dict) or scores.get("v") != SCORES_VERSION or not isinstance(scores.get("metrics"), dict):
        return None
    return scores


class ReadOnlyS3Store:
    """Read-only interface to the existing Factor-Lake S3 results prefix."""

    def __init__(
        self,
        bucket: Optional[str] = None,
        prefix: Optional[str] = None,
        region: Optional[str] = None,
        client: Optional[Any] = None,
    ):
        self.bucket = bucket or os.environ.get("FACTOR_LAKE_S3_BUCKET") or os.environ.get("DATA_BUCKET", "")
        self.prefix = (
            prefix if prefix is not None else os.environ.get("FACTOR_LAKE_S3_PREFIX", "factor-lake-data")
        ).strip("/")
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self._client = client
        self._scored_cache: Optional[Tuple[float, Dict[str, Any]]] = None
        self._analysis_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    @property
    def configured(self) -> bool:
        return bool(self.bucket)

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            self._client = boto3.client("s3", region_name=self.region)
        return self._client

    def _key(self, filename: str) -> str:
        return f"{self.prefix}/{filename}" if self.prefix else filename

    def normalize_id(self, raw: str) -> str:
        clean = (raw or "").strip().strip("`\"'").lower()
        if not ANALYSIS_ID_RE.match(clean):
            raise SavedAnalysisNotFoundError(
                "Analysis ID must be a 64-character lowercase hexadecimal string."
            )
        return clean

    def load_saved_analysis(self, raw_id: str) -> Dict[str, Any]:
        """Reads `backtest-results/<id>.json` (read-only) for WRDS or Legacy saved runs."""
        analysis_id = self.normalize_id(raw_id)
        if not self.configured:
            raise SavedAnalysisNotFoundError("S3 data bucket is not configured (set FACTOR_LAKE_S3_BUCKET).")
        key = self._key(f"{RESULTS_DIR}/{analysis_id}.json")
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=key)
            body = json.loads(resp["Body"].read().decode("utf-8"))
            meta = resp.get("Metadata") or {}
        except Exception as exc:
            raise SavedAnalysisNotFoundError(f"Could not read saved analysis {analysis_id[:12]}: {exc}") from exc

        if not isinstance(body, dict) or "job" not in body or "result" not in body:
            raise SavedAnalysisNotFoundError("Saved object is missing job or result fields.")
        if body["job"].get("kind") != "backtest":
            raise SavedAnalysisNotFoundError(f"ID refers to a {body['job'].get('kind')} job, not a backtest.")
        return {
            "id": analysis_id,
            "job": body["job"],
            "result": body["result"],
            "computed_at": meta.get("computed_at"),
            "summary": meta.get("summary"),
        }

    def load_saved_record(self, raw_id: str) -> Dict[str, Any]:
        """
        A saved analysis as a completed run record ({'run_id', 'analysis_id', 'job', 'result',
        'name', 'status'}), from this container's cache or from S3. Raises
        SavedAnalysisNotFoundError. The caller gets its own dict, so changing it changes
        nothing for the next reader.
        """
        analysis_id = self.normalize_id(raw_id)
        cached = self._analysis_cache.get(analysis_id)
        if cached is None:
            loaded = self.load_saved_analysis(analysis_id)
            cached = {
                "run_id": loaded["id"],
                "analysis_id": loaded["id"],
                "job": loaded["job"],
                "result": loaded["result"],
                "name": loaded.get("summary") or f"Saved {loaded['id'][:8]}",
                "status": "completed",
            }
            self._analysis_cache[analysis_id] = cached
            while len(self._analysis_cache) > ANALYSIS_CACHE_SIZE:
                self._analysis_cache.popitem(last=False)
        else:
            self._analysis_cache.move_to_end(analysis_id)
        return dict(cached)

    def list_scored_analyses(self, refresh: bool = False) -> Dict[str, Any]:
        """
        Every saved analysis with its scores, for the scoreboard, without downloading any:
        {'entries': [{'analysis_id', 'saved_at' (UTC datetime), 'summary', 'scores' (None when
        saved before scores were recorded)}] newest first, cohort comparisons and ranked lists
        left out; 'total': saved results found; 'read_at': time.time() of the listing}.

        The whole results folder is listed page by page. The answer is kept for
        SCORES_CACHE_SECONDS unless `refresh` is set. Raises SavedAnalysisListError.
        """
        if not self.configured:
            return {"entries": [], "total": 0, "read_at": time.time()}
        if not refresh and self._scored_cache and time.time() - self._scored_cache[0] < SCORES_CACHE_SECONDS:
            return self._scored_cache[1]

        found = sorted(self._list_result_ids(), reverse=True)[:MAX_LISTED]
        with ThreadPoolExecutor(max_workers=HEAD_WORKERS) as pool:
            metadata = list(pool.map(lambda item: self._metadata(item[1]), found))
        entries = []
        for (last_modified, analysis_id), meta in zip(found, metadata):
            if meta is None or meta.get("kind") in NOT_ANALYSES:
                continue
            entries.append({
                "analysis_id": analysis_id,
                "saved_at": _saved_at(last_modified, meta),
                "summary": meta.get("summary"),
                "scores": decode_scores(meta.get("scores")),
            })
        entries.sort(key=lambda e: e["saved_at"], reverse=True)
        listing = {"entries": entries, "total": len(found), "read_at": time.time()}
        self._scored_cache = (time.time(), listing)
        return listing

    def _list_result_ids(self) -> List[Tuple[datetime, str]]:
        """(LastModified, analysis ID) of every saved result: every page of the results folder."""
        prefix = self._key(f"{RESULTS_DIR}/")
        found: List[Tuple[datetime, str]] = []
        token = None
        try:
            while True:
                page = self.client.list_objects_v2(
                    Bucket=self.bucket, Prefix=prefix, **({"ContinuationToken": token} if token else {})
                )
                for obj in page.get("Contents", []):
                    name = obj["Key"][len(prefix):]
                    if name.endswith(".json") and ANALYSIS_ID_RE.match(name[:-5]):
                        found.append((obj["LastModified"], name[:-5]))
                token = page.get("NextContinuationToken")
                if not page.get("IsTruncated") or not token:
                    break
        except Exception as exc:
            raise SavedAnalysisListError(f"Could not list saved analyses in S3: {exc}") from exc
        return found

    def _metadata(self, analysis_id: str) -> Optional[Dict[str, str]]:
        """A saved result's S3 metadata, or None when it cannot be read (e.g. deleted since the listing)."""
        try:
            head = self.client.head_object(Bucket=self.bucket, Key=self._key(f"{RESULTS_DIR}/{analysis_id}.json"))
        except Exception:
            return None
        return head.get("Metadata") or {}


def _saved_at(last_modified: datetime, metadata: Dict[str, str]) -> datetime:
    """When a result was saved: its LastModified, or the first-saved field when its metadata was rewritten."""
    try:
        return datetime.fromisoformat(metadata[FIRST_SAVED_FIELD].replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return last_modified
