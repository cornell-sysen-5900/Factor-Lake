"""In-memory stand-ins for the boto3 clients the app and the deploy script use (no real AWS calls)."""

import io
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple


class FakeClientError(Exception):
    """Shaped like botocore.exceptions.ClientError: the code is in response['Error']['Code']."""

    def __init__(self, code: str, operation: str, message: str = ""):
        super().__init__(f"An error occurred ({code}) when calling the {operation} operation: {message or code}")
        self.response = {"Error": {"Code": code, "Message": message or code}}
        self.operation_name = operation


class FakeS3:
    """
    S3 with the calls the run store makes. `can_list=False` behaves like a role without
    s3:ListBucket: listing is refused and a missing object answers AccessDenied, not NoSuchKey.
    """

    def __init__(self, clock: Optional[Callable[[], float]] = None, page_size: int = 1000):
        self.objects: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.clock = clock
        self.page_size = page_size
        self.can_list = True
        self.can_delete = True
        self.calls: List[Tuple[str, str]] = []

    def _now(self) -> datetime:
        if self.clock is None:
            return datetime.now(timezone.utc)
        return datetime.fromtimestamp(self.clock(), tz=timezone.utc)

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> Dict[str, Any]:  # noqa: N803
        self.calls.append(("put_object", Key))
        self.objects[(Bucket, Key)] = {"Body": bytes(Body), "LastModified": self._now(), **kwargs}
        return {}

    def get_object(self, Bucket: str, Key: str) -> Dict[str, Any]:  # noqa: N803
        self.calls.append(("get_object", Key))
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise FakeClientError("NoSuchKey" if self.can_list else "AccessDenied", "GetObject")
        return {"Body": io.BytesIO(obj["Body"]), "LastModified": obj["LastModified"]}

    def delete_object(self, Bucket: str, Key: str) -> Dict[str, Any]:  # noqa: N803
        self.calls.append(("delete_object", Key))
        if not self.can_delete:
            raise FakeClientError("AccessDenied", "DeleteObject")
        self.objects.pop((Bucket, Key), None)
        return {}

    def list_objects_v2(self, Bucket: str, Prefix: str = "", ContinuationToken: Optional[str] = None,  # noqa: N803
                        **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(("list_objects_v2", Prefix))
        if not self.can_list:
            raise FakeClientError("AccessDenied", "ListObjectsV2")
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + self.page_size]
        more = start + self.page_size < len(keys)
        return {
            "Contents": [{"Key": k, "LastModified": self.objects[(Bucket, k)]["LastModified"]} for k in page],
            "IsTruncated": more,
            **({"NextContinuationToken": str(start + self.page_size)} if more else {}),
        }

    def keys(self, bucket: str) -> List[str]:
        return sorted(k for b, k in self.objects if b == bucket)
