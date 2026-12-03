#!/usr/bin/env python3
"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: scripts/build_daily_returns.py
PURPOSE: Builds a WRDS folder's returns_daily.parquet (volatility targeting's daily returns) from its S3 daily prices
         and uploads it to that folder. Dry run unless --upload. Only adds that file; never changes another one.

Usage (from the repo root; the AWS keys come from .streamlit/secrets.toml, or else from .env or the environment):
    uv run python scripts/build_daily_returns.py                          # the code's folder, dry run
    uv run python scripts/build_daily_returns.py --upload
    uv run python scripts/build_daily_returns.py --data-dir wrds_2026_11 --output returns_daily.parquet

The file is (date, permno, ret), built by src/wrds_vol_target.read_daily_returns from
s3://<bucket>/factor-lake-data/<data dir>/prices_daily/: every stock's daily return (float32; the delisting return on
CRSP's delisting row) from src/wrds_vol_target.DAILY_RETURNS_START on, sorted by permno and date. The backtest Lambda
reads it for jobs with volatility targeting. If the folder already has the file, the script stops without building or
uploading. --output also writes the built file locally, to inspect it. After the upload it reads the object back and
checks its size and ETag (the MD5 of the body, for a single-part upload).

Like scripts/build_dollar_volume.py this is a stopgap: at the next data refresh s08_export should write the file with
the other outputs (pipeline/PLAN.md).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import time
from pathlib import Path

import boto3
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_dollar_volume import FOLDER, exists  # noqa: E402
from scripts.upload_wrds import s3_client  # noqa: E402
from src.s3_client import DEFAULT_BUCKET, DEFAULT_PREFIX, S3DataManager  # noqa: E402
from src.wrds_data import RETURNS_DAILY_FILE, wrds_dir  # noqa: E402
from src.wrds_liquidity import daily_years  # noqa: E402
from src.wrds_vol_target import read_daily_returns  # noqa: E402


def client(secrets: Path, env: Path):
    """S3 client from the Streamlit secrets when that file exists, else from .env or the environment."""
    if secrets.exists():
        return s3_client(secrets)
    load_dotenv(env)
    return boto3.client('s3', region_name=os.environ.get('AWS_DEFAULT_REGION') or 'us-east-1')


def build(manager: S3DataManager, data_dir: str) -> bytes:
    """The Parquet bytes of the folder's daily returns table."""
    read_bytes = lambda filename: manager.read_bytes(f'{data_dir}/{filename}')  # noqa: E731
    table = read_daily_returns(read_bytes, daily_years(read_bytes))
    body = io.BytesIO()
    table.to_parquet(body, index=False, compression='zstd')
    print(f"  {len(table):,} rows, {table['date'].min().date()} to {table['date'].max().date()}, "
          f"{table['permno'].nunique():,} permnos, {table['date'].nunique():,} trading days, "
          f"{table.memory_usage(deep=True).sum() / 1e6:,.0f} MB in memory")
    return body.getvalue()


def main(argv: list[str] | None = None, s3=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-dir', default=None, help="WRDS folder under the prefix (default: the code's, "
                                                         "src/wrds_data.wrds_dir())")
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    parser.add_argument('--upload', action='store_true', help="upload the file (default: build it, upload nothing)")
    parser.add_argument('--output', type=Path, default=None, help="also write the built file here")
    parser.add_argument('--secrets', type=Path, default=PROJECT_ROOT / '.streamlit' / 'secrets.toml')
    parser.add_argument('--env', type=Path, default=PROJECT_ROOT / '.env',
                        help="file with the AWS keys when there is no secrets file (default: .env)")
    args = parser.parse_args(argv)
    data_dir = (args.data_dir or wrds_dir()).strip('/')
    if not FOLDER.match(data_dir):
        sys.exit(f"Refusing {data_dir!r}: only a WRDS folder (wrds_YYYY_MM) gets this file.")
    if s3 is None:
        s3 = client(args.secrets, args.env)
    manager = S3DataManager(bucket=args.bucket, prefix=DEFAULT_PREFIX, client=s3)
    key = manager.object_key(f'{data_dir}/{RETURNS_DAILY_FILE}')

    if exists(s3, args.bucket, key):
        print(f"s3://{args.bucket}/{key} already exists; nothing built or uploaded (this script never replaces it).")
        return 1
    print(f"Building {RETURNS_DAILY_FILE} from s3://{args.bucket}/{DEFAULT_PREFIX}/{data_dir}/prices_daily/")
    started = time.perf_counter()
    body = build(manager, data_dir)
    md5 = hashlib.md5(body, usedforsecurity=False).hexdigest()
    print(f"  {len(body):,} bytes, MD5 {md5}, built in {time.perf_counter() - started:.0f} s")
    if args.output:
        args.output.write_bytes(body)
        print(f"  Written to {args.output}")
    if not args.upload:
        print("Dry run: nothing uploaded (add --upload).")
        return 0

    s3.put_object(Bucket=args.bucket, Key=key, Body=body, ContentType='application/vnd.apache.parquet')
    head = s3.head_object(Bucket=args.bucket, Key=key)
    size, etag = int(head['ContentLength']), head['ETag'].strip('"')
    print(f"Uploaded s3://{args.bucket}/{key}: {size:,} bytes, ETag {etag}")
    if size != len(body):
        print(f"FAIL: S3 has {size:,} bytes, the file has {len(body):,}.")
        return 2
    if etag != md5:          # e.g. KMS encryption: the ETag is not the MD5, so compare the content
        if s3.get_object(Bucket=args.bucket, Key=key)['Body'].read() != body:
            print("FAIL: the object read back differs from the file.")
            return 2
        print("Check: size matches; the ETag is not the MD5 (encryption), and the content read back matches.")
    else:
        print("Check: size and ETag (MD5) match.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
