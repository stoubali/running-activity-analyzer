"""Request-level analysis entry point: bytes in, JSON text out.

Wraps engine_bridge.analyze: size-checks the upload, parses the optional
plan JSON, writes the FIT bytes to a temporary file, runs the engine and
always removes the temporary file.
"""
import json
import os
import tempfile

import engine_bridge

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

_PLAN_KEYS = ("kind", "reps", "target", "rest")


class UploadTooLarge(Exception):
    pass


def _parse_plan(plan_text):
    try:
        plan = json.loads(plan_text)
    except Exception:
        return None
    if isinstance(plan, dict):
        return {key: plan.get(key) for key in _PLAN_KEYS}
    return plan


def analyze_request(file_bytes, plan_text):
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise UploadTooLarge("upload exceeds %d bytes" % MAX_UPLOAD_BYTES)
    plan = _parse_plan(plan_text)
    fd, path = tempfile.mkstemp(suffix=".fit")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(file_bytes)
        result = engine_bridge.analyze(path, plan)
    finally:
        os.remove(path)
    return json.dumps(result, allow_nan=False)
