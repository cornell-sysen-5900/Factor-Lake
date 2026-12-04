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


class FakeLambda:
    """
    The Lambda control plane with the calls the direct deploy script makes. Operations named
    in `denied` raise AccessDeniedException. A new or updated function needs `pending_polls`
    reads before it reports Active / Successful, as a real one does.
    """

    def __init__(self, pending_polls: int = 1):
        self.functions: Dict[str, Dict[str, Any]] = {}
        self.urls: Dict[str, Dict[str, Any]] = {}
        self.permissions: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.concurrency: Dict[str, int] = {}
        self.code: Dict[str, bytes] = {}
        self.denied: set = set()
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.pending_polls = pending_polls
        self._pending: Dict[str, int] = {}
        self.invoke_answer: Any = {"ok": True, "run_store": "s3", "checks": []}

    def _call(self, operation: str, **kwargs: Any) -> None:
        self.calls.append((operation, kwargs))
        if operation in self.denied:
            raise FakeClientError("AccessDeniedException", operation)

    def _existing(self, operation: str, name: str) -> Dict[str, Any]:
        if name not in self.functions:
            raise FakeClientError("ResourceNotFoundException", operation)
        return self.functions[name]

    def operations(self) -> List[str]:
        return [operation for operation, _ in self.calls]

    def writes(self) -> List[str]:
        return [op for op in self.operations() if not op.startswith("get_") and op != "invoke"]

    def get_function_configuration(self, FunctionName: str) -> Dict[str, Any]:  # noqa: N803
        self._call("get_function_configuration", FunctionName=FunctionName)
        config = dict(self._existing("GetFunctionConfiguration", FunctionName))
        left = self._pending.get(FunctionName, 0)
        if left > 0:
            self._pending[FunctionName] = left - 1
            config.update({"State": "Pending", "LastUpdateStatus": "InProgress"})
        else:
            config.update({"State": "Active", "LastUpdateStatus": "Successful"})
        return config

    def create_function(self, FunctionName: str, Code: Dict[str, bytes], **settings: Any) -> Dict[str, Any]:  # noqa: N803
        self._call("create_function", FunctionName=FunctionName, **settings)
        if FunctionName in self.functions:
            raise FakeClientError("ResourceConflictException", "CreateFunction")
        self.functions[FunctionName] = {"FunctionName": FunctionName, **settings}
        self.code[FunctionName] = Code["ZipFile"]
        self._pending[FunctionName] = self.pending_polls
        return dict(self.functions[FunctionName])

    def update_function_code(self, FunctionName: str, ZipFile: bytes, **kwargs: Any) -> Dict[str, Any]:  # noqa: N803
        self._call("update_function_code", FunctionName=FunctionName)
        self._existing("UpdateFunctionCode", FunctionName)
        self.code[FunctionName] = ZipFile
        self._pending[FunctionName] = self.pending_polls
        return {}

    def update_function_configuration(self, FunctionName: str, **settings: Any) -> Dict[str, Any]:  # noqa: N803
        self._call("update_function_configuration", FunctionName=FunctionName, **settings)
        self._existing("UpdateFunctionConfiguration", FunctionName).update(settings)
        self._pending[FunctionName] = self.pending_polls
        return {}

    def _url(self, name: str) -> str:
        return f"https://{name.lower()}-fake.lambda-url.us-east-1.on.aws/"

    def create_function_url_config(self, FunctionName: str, AuthType: str) -> Dict[str, Any]:  # noqa: N803
        self._call("create_function_url_config", FunctionName=FunctionName, AuthType=AuthType)
        self._existing("CreateFunctionUrlConfig", FunctionName)
        if FunctionName in self.urls:
            raise FakeClientError("ResourceConflictException", "CreateFunctionUrlConfig")
        self.urls[FunctionName] = {"AuthType": AuthType, "FunctionUrl": self._url(FunctionName)}
        return dict(self.urls[FunctionName])

    def update_function_url_config(self, FunctionName: str, AuthType: str) -> Dict[str, Any]:  # noqa: N803
        self._call("update_function_url_config", FunctionName=FunctionName, AuthType=AuthType)
        if FunctionName not in self.urls:
            raise FakeClientError("ResourceNotFoundException", "UpdateFunctionUrlConfig")
        self.urls[FunctionName]["AuthType"] = AuthType
        return dict(self.urls[FunctionName])

    def delete_function_url_config(self, FunctionName: str) -> Dict[str, Any]:  # noqa: N803
        self._call("delete_function_url_config", FunctionName=FunctionName)
        if FunctionName not in self.urls:
            raise FakeClientError("ResourceNotFoundException", "DeleteFunctionUrlConfig")
        del self.urls[FunctionName]
        return {}

    def add_permission(self, FunctionName: str, StatementId: str, **statement: Any) -> Dict[str, Any]:  # noqa: N803
        self._call("add_permission", FunctionName=FunctionName, StatementId=StatementId, **statement)
        self._existing("AddPermission", FunctionName)
        statements = self.permissions.setdefault(FunctionName, {})
        if StatementId in statements:
            raise FakeClientError("ResourceConflictException", "AddPermission")
        statements[StatementId] = statement
        return {}

    def remove_permission(self, FunctionName: str, StatementId: str) -> Dict[str, Any]:  # noqa: N803
        self._call("remove_permission", FunctionName=FunctionName, StatementId=StatementId)
        if StatementId not in self.permissions.get(FunctionName, {}):
            raise FakeClientError("ResourceNotFoundException", "RemovePermission")
        del self.permissions[FunctionName][StatementId]
        return {}

    def put_function_concurrency(self, FunctionName: str, ReservedConcurrentExecutions: int) -> Dict[str, Any]:  # noqa: N803
        self._call("put_function_concurrency", FunctionName=FunctionName)
        self.concurrency[FunctionName] = ReservedConcurrentExecutions
        return {}

    def delete_function(self, FunctionName: str) -> Dict[str, Any]:  # noqa: N803
        self._call("delete_function", FunctionName=FunctionName)
        self._existing("DeleteFunction", FunctionName)
        # Deleting a function removes its URL, its resource policy and its concurrency setting
        for part in (self.functions, self.urls, self.permissions, self.concurrency, self.code):
            part.pop(FunctionName, None)
        return {}

    def invoke(self, FunctionName: str, InvocationType: str, Payload: bytes) -> Dict[str, Any]:  # noqa: N803
        self._call("invoke", FunctionName=FunctionName, Payload=Payload)
        self._existing("Invoke", FunctionName)
        import json
        return {"Payload": io.BytesIO(json.dumps(self.invoke_answer).encode("utf-8"))}
