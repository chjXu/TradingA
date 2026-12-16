"""稳定的行情面板内容指纹。"""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import pandas as pd

__all__ = ["fingerprint_frames"]


def fingerprint_frames(frames: Mapping[str, pd.DataFrame]) -> str:
    """对标准化后的行情面板生成 SHA-256。"""
    digest = hashlib.sha256()
    for code in sorted(frames):
        frame = frames[code]
        digest.update(str(code).encode("utf-8"))
        digest.update(b"\0")
        metadata = json.dumps(
            {
                "columns": [str(column) for column in frame.columns],
                "dtypes": [str(dtype) for dtype in frame.dtypes],
                "rows": len(frame),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest.update(metadata.encode("utf-8"))
        digest.update(b"\0")
        if len(frame):
            hashed = pd.util.hash_pandas_object(frame, index=True, categorize=True)
            digest.update(hashed.to_numpy(dtype="uint64", copy=False).tobytes())
        digest.update(b"\0")
    return digest.hexdigest()
