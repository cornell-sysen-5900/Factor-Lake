"""
Read-only S3 reader for saved analyses, scoreboard metadata, and holdings.
Never writes to or modifies the existing S3 bucket.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

ANALYSIS_ID_RE = re.compile(r"^[0-9a-f]{64}$")
RESULTS_DIR = "backtest-results"


class SavedAnalysisNotFoundError(ValueError):
    """Raised when an analysis ID is invalid or cannot be read from S3."""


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

    def list_scoreboard_entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Reads S3 object metadata scores without downloading full backtest JSONs."""
        if not self.configured:
            return []
        prefix = self._key(f"{RESULTS_DIR}/")
        try:
            resp = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix, MaxKeys=min(limit * 3, 200))
        except Exception:
            return []

        entries: List[Dict[str, Any]] = []
        for obj in resp.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".json"):
                continue
            analysis_id = key.rsplit("/", 1)[-1][:-5]
            if not ANALYSIS_ID_RE.match(analysis_id):
                continue
            try:
                head = self.client.head_object(Bucket=self.bucket, Key=key)
                meta = head.get("Metadata") or {}
                if meta.get("kind") != "backtest" or not meta.get("scores"):
                    continue
                scores = json.loads(meta["scores"])
                entries.append({
                    "analysis_id": analysis_id,
                    "saved_at": obj.get("LastModified"),
                    "summary": meta.get("summary") or "",
                    "scores": scores,
                })
            except Exception:
                continue
            if len(entries) >= limit:
                break
        return entries
