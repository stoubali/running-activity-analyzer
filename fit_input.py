"""Shared FIT input validation and friendly errors for all CLIs.

Developer note (not shown to users): set RUNNING_ANALYZER_DEBUG=1 to let UNEXPECTED
errors propagate with their original exception and full traceback. Expected input errors
(missing, empty, not FIT, truncated, no records) stay friendly in every mode.
"""
import functools
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from fitparse.utils import FitCRCError, FitEOFError, FitHeaderError

MESSAGES = {
    "missing":    "We couldn't find {path}. Check the file name, or choose another file.",
    "folder":     "{path} is a folder, not a workout file. Choose a .fit file instead.",
    "no_access":  "We couldn't open {path}. Access to it was denied. Choose another file.",
    "empty":      "{path} is empty. Choose another file.",
    "not_fit":    "We couldn't read {path}. It doesn't look like a supported workout file. "
                  "Choose another file.",
    "incomplete": "We couldn't read all of {path}. It may be incomplete or damaged. "
                  "Choose another file.",
    "no_records": "We found no recorded activity data in {path}. The file can be read, but it "
                  "holds no workout data. Choose another file.",
    "unexpected": "Something unexpected stopped the analysis of {path}. "
                  "Try again, or choose another file.",
}


class FitInputError(Exception):
    """A problem with the input file that has a friendly, user-facing message."""


def debug_enabled():
    return os.environ.get("RUNNING_ANALYZER_DEBUG") == "1"


def _err(key, path, cause=None):
    e = FitInputError(MESSAGES[key].format(path=path))
    e.__cause__ = cause
    return e


def check_fit_path(path):
    p = Path(path)
    if not p.exists():
        raise _err("missing", path)
    if p.is_dir():
        raise _err("folder", path)
    try:
        if p.stat().st_size == 0:
            raise _err("empty", path)
        with open(p, "rb"):
            pass
    except PermissionError as e:
        raise _err("no_access", path, e)


@contextmanager
def translate_fit_errors(path):
    """Wrap parsing. fitparse raises while ITERATING, so the loop must be inside this block."""
    try:
        yield
    except FitInputError:
        raise
    except FitHeaderError as e:
        raise _err("not_fit", path, e)
    except (FitEOFError, FitCRCError) as e:
        raise _err("incomplete", path, e)
    except PermissionError as e:
        raise _err("no_access", path, e)
    except FileNotFoundError as e:
        raise _err("missing", path, e)
    except MemoryError:
        raise
    except Exception as e:  # other FitParseError, struct.error, KeyError, IndexError, ...
        if debug_enabled():
            raise  # original exception, unchanged, full traceback
        raise _err("unexpected", path, e)


def require_usable_records(rows, path, need_timestamps=True):
    """Reject only: no records at all, or (when need_timestamps) no record with a timestamp.
    Mixed records are NOT rejected and nothing is filtered."""
    if not rows:
        raise _err("no_records", path)
    if need_timestamps and all(r.get("timestamp") is None for r in rows):
        raise _err("no_records", path)


def cli_guard(main):
    @functools.wraps(main)
    def wrapper(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except FitInputError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        except MemoryError:
            raise
        except Exception:  # SystemExit and KeyboardInterrupt are not Exception: they pass through
            if debug_enabled():
                raise
            path = sys.argv[1] if len(sys.argv) > 1 else "the file"
            print("Error: " + MESSAGES["unexpected"].format(path=path), file=sys.stderr)
            sys.exit(1)
    return wrapper
