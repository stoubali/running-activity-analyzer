"""Tests for plan_preview.build_plan_preview (MVP Step 2 data contract)."""
import ast
import json
import math
import sys
import types
from pathlib import Path

import pytest

import plan_preview
import workout_plan

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_PREVIEW_PATH = REPO_ROOT / "plan_preview.py"
WORKOUT_PLAN_PATH = REPO_ROOT / "workout_plan.py"
THIS_FILE_PATH = Path(__file__).resolve()

FIELD_NAMES = [
    "reps",
    "work_distance_m", "work_duration_s",
    "recovery_distance_m", "recovery_duration_s",
    "warmup_distance_m", "warmup_duration_s",
    "cooldown_distance_m", "cooldown_duration_s",
    "target_pace_s_per_km",
]

TOP_LEVEL_KEYS = ["payload_version", "ok", "fields", "issues", "paths"]
OUTCOME_KEYS = ["status", "unsupported", "ignored", "placeholders"]
ISSUE_KEYS = ["code", "field", "severity"]

# Inputs (a) to (g) of the specification.
JSON_CASES = [
    ("a_paused_distance_2x1000m_rec180s",
     dict(reps=2, work_distance_m=1000, recovery_duration_s=180)),
    ("b_continuous_time_15x60s_rec60s",
     dict(reps=15, work_duration_s=60, recovery_duration_s=60)),
    ("c_full_plan",
     dict(reps=6, work_distance_m=800, recovery_duration_s=90,
          warmup_duration_s=900, cooldown_distance_m=1000,
          target_pace_s_per_km=225)),
    ("d_distance_recovery",
     dict(reps=5, work_distance_m=1000, recovery_distance_m=200,
          warmup_distance_m=2000, cooldown_duration_s=600)),
    ("e_single_rep_no_recovery",
     dict(reps=1, work_duration_s=60)),
    ("f_warning_only_reps1_with_recovery_duration",
     dict(reps=1, work_duration_s=60, recovery_duration_s=90)),
    ("g_invalid_many_errors",
     dict(reps=0, work_distance_m=1000, work_duration_s=60,
          recovery_duration_s=-1, warmup_duration_s=0,
          target_pace_s_per_km=0)),
]

# Adversarial inputs: each must still yield a JSON-safe payload with
# ok False, fields None and paths None.
ADVERSARIAL_CASES = [
    ("reps_true", dict(reps=True, work_duration_s=60)),
    ("reps_float_2_0", dict(reps=2.0, work_duration_s=60)),
    ("reps_nan", dict(reps=float("nan"), work_duration_s=60)),
    ("work_duration_inf", dict(reps=1, work_duration_s=float("inf"))),
    ("work_distance_str", dict(reps=1, work_distance_m="5")),
    ("recovery_duration_huge_int",
     dict(reps=1, work_duration_s=60, recovery_duration_s=10 ** 400)),
    ("recovery_distance_complex",
     dict(reps=1, work_duration_s=60, recovery_distance_m=complex(1, 2))),
    ("warmup_duration_list", dict(reps=1, work_duration_s=60,
                                  warmup_duration_s=[1])),
    ("target_pace_true", dict(reps=1, work_duration_s=60,
                              target_pace_s_per_km=True)),
]

ALL_CASES = JSON_CASES + ADVERSARIAL_CASES


def _assert_json_value(x, trail="payload"):
    """Recursively allow ONLY dict (str keys), list, str, int, float,
    bool and None, checking type(x) exactly."""
    t = type(x)
    assert t in (dict, list, str, int, float, bool, type(None)), \
        f"{trail}: disallowed type {t!r}"
    if t is dict:
        for k, v in x.items():
            assert type(k) is str, f"{trail}: non-str dict key {k!r}"
            _assert_json_value(v, f"{trail}.{k}")
    elif t is list:
        for i, v in enumerate(x):
            _assert_json_value(v, f"{trail}[{i}]")
    elif t is float:
        assert math.isfinite(x), f"{trail}: non-finite float {x!r}"


def _assert_no_message_keys(x, trail="payload"):
    if type(x) is dict:
        for k, v in x.items():
            assert k != "message", f"{trail}: unexpected 'message' key"
            _assert_no_message_keys(v, f"{trail}.{k}")
    elif type(x) is list:
        for i, v in enumerate(x):
            _assert_no_message_keys(v, f"{trail}[{i}]")


def _collect_string_values(x, out):
    t = type(x)
    if t is str:
        out.append(x)
    elif t is dict:
        for v in x.values():
            _collect_string_values(v, out)
    elif t is list:
        for v in x:
            _collect_string_values(v, out)


def _iter_grid_cases():
    """Yield (kwargs, case_id) for every parity-grid combination.

    reps in {1, 2}; work in {distance 1000.0 m, duration 60.0 s};
    recovery in {absent, duration 90.0 s, distance 200.0 m};
    warm-up in {absent, duration 900.0 s, distance 2000.0 m};
    cool-down in {absent, duration 600.0 s, distance 1000.0 m};
    pace in {absent, 225.0}. Total: 2*2*3*3*3*2 = 216.
    """
    for reps in (1, 2):
        for work_kind, work_kwargs in (
                ("distance", {"work_distance_m": 1000.0}),
                ("duration", {"work_duration_s": 60.0})):
            for rec_kind, rec_kwargs in (
                    ("none", {}),
                    ("duration", {"recovery_duration_s": 90.0}),
                    ("distance", {"recovery_distance_m": 200.0})):
                for warm_kind, warm_kwargs in (
                        ("none", {}),
                        ("duration", {"warmup_duration_s": 900.0}),
                        ("distance", {"warmup_distance_m": 2000.0})):
                    for cool_kind, cool_kwargs in (
                            ("none", {}),
                            ("duration", {"cooldown_duration_s": 600.0}),
                            ("distance", {"cooldown_distance_m": 1000.0})):
                        for pace in (None, 225.0):
                            kwargs = {"reps": reps}
                            kwargs.update(work_kwargs)
                            kwargs.update(rec_kwargs)
                            kwargs.update(warm_kwargs)
                            kwargs.update(cool_kwargs)
                            if pace is not None:
                                kwargs["target_pace_s_per_km"] = pace
                            case_id = "|".join([
                                f"reps={reps}",
                                f"work={work_kind}",
                                f"recovery={rec_kind}",
                                f"warmup={warm_kind}",
                                f"cooldown={cool_kind}",
                                f"pace={'225' if pace is not None else 'none'}",
                            ])
                            yield kwargs, case_id


_GRID_CASES = list(_iter_grid_cases())


def _adapter_expectation(adapter, plan, path):
    """Run a REAL adapter and convert its outcome to the payload shape."""
    try:
        r = adapter(plan)
    except workout_plan.UnsupportedForPathError as e:
        assert e.path == path, \
            f"adapter raised for wrong path: {e.path!r} != {path!r}"
        return {"status": "unsupported",
                "unsupported": {"code": e.code, "field": e.field},
                "ignored": [],
                "placeholders": []}
    assert type(r) is workout_plan.AdapterResult, \
        f"{path}: adapter returned {type(r)!r}, not AdapterResult"
    assert type(r.args) is tuple
    assert type(r.ignored) is tuple
    assert type(r.placeholders) is tuple
    for entry in list(r.ignored) + list(r.placeholders):
        assert type(entry) is tuple and len(entry) == 2 \
            and all(type(x) is str for x in entry), \
            f"{path}: malformed adapter entry {entry!r}"
    return {"status": "accepted",
            "unsupported": None,
            "ignored": [{"code": c, "field": f} for c, f in r.ignored],
            "placeholders": [{"code": c, "field": f}
                             for c, f in r.placeholders]}


# ---------------------------------------------------------------- test 1

def test_contract_shape():
    assert plan_preview.PAYLOAD_VERSION == 1
    assert type(plan_preview.PAYLOAD_VERSION) is int

    kwargs = dict(reps=2, work_distance_m=1000, recovery_duration_s=180)
    payload = plan_preview.build_plan_preview(**kwargs)
    assert payload["payload_version"] == 1
    assert type(payload["payload_version"]) is int
    assert list(payload.keys()) == TOP_LEVEL_KEYS
    assert set(payload.keys()) == set(TOP_LEVEL_KEYS)

    for path in ("segments", "detect"):
        assert list(payload["paths"][path].keys()) == OUTCOME_KEYS
        assert set(payload["paths"][path].keys()) == set(OUTCOME_KEYS)

    result = workout_plan.plan_from_fields(**kwargs)
    assert set(payload["fields"].keys()) == set(FIELD_NAMES)
    assert set(payload["fields"].keys()) == set(result.plan.as_fields())
    assert set(result.plan.as_fields()) == set(FIELD_NAMES)

    # The Step 1 contract is untouched: as_fields carries no version keys.
    af = result.plan.as_fields()
    assert "payload_version" not in af
    assert "schema_version" not in af

    # Issue entries expose exactly code/field/severity, in that order.
    bad = plan_preview.build_plan_preview(reps=0, work_distance_m=1000,
                                          work_duration_s=60)
    assert bad["ok"] is False
    assert bad["fields"] is None
    assert bad["paths"] is None
    for issue in bad["issues"]:
        assert list(issue.keys()) == ISSUE_KEYS


# ---------------------------------------------------------------- test 2

@pytest.mark.parametrize("label,kwargs", JSON_CASES,
                         ids=[c[0] for c in JSON_CASES])
def test_payload_is_real_json(label, kwargs):
    payload = plan_preview.build_plan_preview(**kwargs)
    s = json.dumps(payload, allow_nan=False)
    back = json.loads(s)
    assert back == payload
    _assert_json_value(payload)


@pytest.mark.parametrize("label,kwargs", ADVERSARIAL_CASES,
                         ids=[c[0] for c in ADVERSARIAL_CASES])
def test_adversarial_inputs_still_json_safe(label, kwargs):
    payload = plan_preview.build_plan_preview(**kwargs)
    s = json.dumps(payload, allow_nan=False)
    back = json.loads(s)
    assert back == payload
    _assert_json_value(payload)
    assert payload["ok"] is False
    assert payload["fields"] is None
    assert payload["paths"] is None


# ---------------------------------------------------------------- test 3

@pytest.mark.parametrize("label,kwargs", ALL_CASES,
                         ids=[c[0] for c in ALL_CASES])
def test_no_message_text_anywhere(label, kwargs):
    payload = plan_preview.build_plan_preview(**kwargs)
    _assert_no_message_keys(payload)
    values = []
    _collect_string_values(payload, values)
    result = workout_plan.plan_from_fields(**kwargs)
    messages = {i.message for i in result.issues}
    assert messages.isdisjoint(values), \
        f"{label}: payload leaks model message text"


# ---------------------------------------------------------------- test 4

@pytest.mark.parametrize("label,kwargs", JSON_CASES,
                         ids=[c[0] for c in JSON_CASES])
def test_mirrors_model(label, kwargs):
    result = workout_plan.plan_from_fields(**kwargs)
    payload = plan_preview.build_plan_preview(**kwargs)
    assert payload["ok"] == result.ok
    expected_issues = [
        {"code": i.code, "field": i.field, "severity": i.severity}
        for i in result.issues]
    assert payload["issues"] == expected_issues
    if result.plan is None:
        assert payload["fields"] is None
        assert payload["paths"] is None
    else:
        af = result.plan.as_fields()
        assert payload["fields"] == af
        assert payload["fields"] is not af


# ---------------------------------------------------------------- test 5

def test_absent_values_stay_none():
    payload = plan_preview.build_plan_preview(reps=2, work_distance_m=1000)
    fields = payload["fields"]
    for key in ("recovery_distance_m", "recovery_duration_s",
                "warmup_distance_m", "warmup_duration_s",
                "cooldown_distance_m", "cooldown_duration_s",
                "target_pace_s_per_km"):
        assert fields[key] is None, f"{key} should be None"


def test_distance_recovery_only_under_distance_key():
    payload = plan_preview.build_plan_preview(
        reps=5, work_distance_m=1000, recovery_distance_m=200,
        warmup_distance_m=2000, cooldown_duration_s=600)
    fields = payload["fields"]
    assert fields["recovery_distance_m"] == 200.0
    assert fields["recovery_duration_s"] is None
    assert fields["warmup_distance_m"] == 2000.0
    assert fields["warmup_duration_s"] is None
    assert fields["cooldown_duration_s"] == 600.0
    assert fields["cooldown_distance_m"] is None


def test_single_rep_no_recovery_placeholder():
    payload = plan_preview.build_plan_preview(reps=1, work_duration_s=60)
    detect = payload["paths"]["detect"]
    assert detect["placeholders"] == [
        {"code": "rest_placeholder_zero", "field": "recovery"}]
    assert payload["fields"]["recovery_distance_m"] is None
    assert payload["fields"]["recovery_duration_s"] is None


def test_ignored_entries_order_full_plan():
    payload = plan_preview.build_plan_preview(
        reps=6, work_distance_m=800, recovery_duration_s=90,
        warmup_duration_s=900, cooldown_distance_m=1000,
        target_pace_s_per_km=225)
    assert payload["paths"]["segments"]["ignored"] == [
        {"code": "warmup_not_analyzed", "field": "warmup"},
        {"code": "cooldown_not_analyzed", "field": "cooldown"},
        {"code": "target_pace_not_analyzed", "field": "target_pace"},
    ]
    # Distance recovery leads the ignored list.
    payload2 = plan_preview.build_plan_preview(
        reps=5, work_distance_m=1000, recovery_distance_m=200,
        warmup_distance_m=2000, cooldown_duration_s=600)
    assert payload2["paths"]["segments"]["ignored"] == [
        {"code": "recovery_distance_not_analyzed", "field": "recovery"},
        {"code": "warmup_not_analyzed", "field": "warmup"},
        {"code": "cooldown_not_analyzed", "field": "cooldown"},
    ]


def test_warning_only_plan():
    payload = plan_preview.build_plan_preview(
        reps=1, work_duration_s=60, recovery_duration_s=90)
    assert payload["ok"] is True
    assert payload["paths"] is not None
    warnings = [i for i in payload["issues"] if i["severity"] == "warning"]
    assert len(warnings) == 1
    assert warnings[0]["code"] == "recovery_unused_single_rep"
    assert warnings[0]["field"] == "recovery"


def test_error_and_warning_both_kept():
    kwargs = dict(reps=1, work_duration_s=60, recovery_duration_s=90,
                  warmup_duration_s=0)
    result = workout_plan.plan_from_fields(**kwargs)
    payload = plan_preview.build_plan_preview(**kwargs)
    assert payload["ok"] is False
    expected = [
        {"code": i.code, "field": i.field, "severity": i.severity}
        for i in result.issues]
    assert payload["issues"] == expected
    severities = {i["severity"] for i in payload["issues"]}
    assert severities == {"error", "warning"}


# ---------------------------------------------------------------- test 6

def test_grid_size_guard():
    cases = list(_iter_grid_cases())
    assert len(cases) == 216
    canonical = {json.dumps(k, sort_keys=True) for k, _ in cases}
    assert len(canonical) == 216
    # Every grid plan is valid: no error-severity issue, plan present.
    for kwargs, _ in cases:
        result = workout_plan.plan_from_fields(**kwargs)
        assert result.ok is True
        assert result.plan is not None
        assert all(i.severity != "error" for i in result.issues)


@pytest.mark.parametrize("kwargs,case_id", _GRID_CASES,
                         ids=[cid for _, cid in _GRID_CASES])
def test_paths_match_real_adapters(kwargs, case_id):
    # 1. Build the plan independently of build_plan_preview.
    result = workout_plan.plan_from_fields(**kwargs)
    assert result.ok is True, f"{case_id}: grid plan not ok"
    assert result.plan is not None, f"{case_id}: grid plan is None"
    assert all(i.severity != "error" for i in result.issues), \
        f"{case_id}: unexpected error-severity issue"

    # 2. The real adapters, resolved at call time, unpatched.
    adapters = (
        (workout_plan.to_segments_args, "segments", "to_segments_args"),
        (workout_plan.to_detect_args, "detect", "to_detect_args"),
    )
    for adapter, path, expected_name in adapters:
        assert type(adapter) is types.FunctionType, \
            f"{case_id}: {expected_name} is not a plain function"
        assert adapter.__module__ == "workout_plan", \
            f"{case_id}: {expected_name}.__module__ == {adapter.__module__!r}"
        assert adapter.__name__ == expected_name, \
            f"{case_id}: unexpected adapter name {adapter.__name__!r}"

    # 3. Execute BOTH real adapters, independently of plan_preview.
    expected = {}
    for adapter, path, _name in adapters:
        expected[path] = _adapter_expectation(adapter, result.plan, path)

    # 4. Build the payload separately.
    payload = plan_preview.build_plan_preview(**kwargs)
    assert payload["ok"] is True, f"{case_id}: payload not ok"
    assert payload["paths"] is not None, f"{case_id}: payload paths is None"

    # 5. Compare each path independently.
    for path, _name in (("segments", "to_segments_args"),
                        ("detect", "to_detect_args")):
        actual = payload["paths"][path]
        exp = expected[path]
        assert list(actual.keys()) == OUTCOME_KEYS, \
            f"{case_id} {path}: outcome keys {list(actual.keys())!r}"
        assert actual == exp, \
            f"{case_id} {path}: payload {actual!r} != adapter {exp!r}"
        assert actual["status"] == exp["status"], \
            f"{case_id} {path}: status"
        assert actual["unsupported"] == exp["unsupported"], \
            f"{case_id} {path}: unsupported"
        assert actual["ignored"] == exp["ignored"], \
            f"{case_id} {path}: ignored"
        assert actual["placeholders"] == exp["placeholders"], \
            f"{case_id} {path}: placeholders"
        assert type(actual["ignored"]) is list
        assert type(actual["placeholders"]) is list
        for entry in actual["ignored"] + actual["placeholders"]:
            assert type(entry) is dict
            assert list(entry.keys()) == ["code", "field"], \
                f"{case_id} {path}: entry keys {list(entry.keys())!r}"
        if actual["unsupported"] is not None:
            assert type(actual["unsupported"]) is dict
            assert list(actual["unsupported"].keys()) == ["code", "field"]


# ---------------------------------------------------------------- test 6d

def _function_node(tree, name):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _assert_no_skip_constructs(func_node, label):
    banned_calls = {"skip", "skipif", "xfail", "importorskip"}
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            f = node.func
            attr = f.attr if isinstance(f, ast.Attribute) else None
            name = f.id if isinstance(f, ast.Name) else attr
            assert name not in banned_calls, \
                f"{label}: banned call {name} at line {node.lineno}"
        if isinstance(node, ast.ExceptHandler):
            t = node.type
            broad = t is None or (
                isinstance(t, ast.Name) and t.id in ("Exception",
                                                     "BaseException")) or (
                isinstance(t, ast.Attribute) and t.attr in ("Exception",
                                                            "BaseException"))
            assert not broad, \
                f"{label}: broad except at line {node.lineno}"
        assert not isinstance(node, ast.Continue), \
            f"{label}: continue at line {node.lineno}"


def test_parity_test_has_no_skip_or_broad_handling():
    tree = ast.parse(THIS_FILE_PATH.read_text(encoding="ascii"))
    _assert_no_skip_constructs(
        _function_node(tree, "test_paths_match_real_adapters"),
        "test_paths_match_real_adapters")
    _assert_no_skip_constructs(_function_node(tree, "_iter_grid_cases"),
                               "_iter_grid_cases")


# ---------------------------------------------------------------- test 7

_BANNED_MODULES = {
    "segments", "detect", "report", "clean_lite", "fit_input", "analyze",
    "clean", "inspect_fit", "explore", "fitparse", "subprocess", "pickle",
}
_BANNED_IDENTIFIERS = {
    "to_segments_args", "to_detect_args", "AdapterResult",
    "UnsupportedForPathError", "PlanValidationError", "build_plan_or_raise",
}
_ALLOWED_WORKOUT_PLAN_ATTRS = {"plan_from_fields", "QuantityKind"}
_BANNED_CALL_NAMES = {"main", "open", "print", "write"}


def _plan_preview_tree():
    return ast.parse(PLAN_PREVIEW_PATH.read_text(encoding="ascii"))


def _iter_code_strings(tree):
    """Yield every Name id, Attribute attr, Constant str and keyword arg
    appearing in code (docstrings/comments are not AST nodes)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield ("name", node.id)
        elif isinstance(node, ast.Attribute):
            yield ("attr", node.attr)
        elif isinstance(node, ast.Constant) and type(node.value) is str:
            yield ("str", node.value)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            yield ("kwarg", node.arg)


def test_plan_preview_imports_only_stdlib_and_workout_plan():
    tree = _plan_preview_tree()
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert imported, "expected at least one import"
    for mod in imported:
        top = mod.split(".")[0]
        assert top in sys.stdlib_module_names or top == "workout_plan", \
            f"unexpected import: {mod}"
        assert top not in _BANNED_MODULES, f"banned import: {mod}"


def test_plan_preview_has_no_adapter_or_detector_references():
    tree = _plan_preview_tree()
    offenders = [(kind, value) for kind, value in _iter_code_strings(tree)
                 if value in _BANNED_IDENTIFIERS]
    assert offenders == [], f"banned identifiers in code: {offenders}"
    # Only plan_from_fields and QuantityKind may be touched on workout_plan.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) \
                and isinstance(node.value, ast.Name) \
                and node.value.id == "workout_plan":
            assert node.attr in _ALLOWED_WORKOUT_PLAN_ATTRS, \
                f"unexpected workout_plan attribute: {node.attr}"


def test_plan_preview_makes_no_io_calls():
    tree = _plan_preview_tree()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                assert f.id not in _BANNED_CALL_NAMES, \
                    f"banned call: {f.id} at line {node.lineno}"
            elif isinstance(f, ast.Attribute):
                assert f.attr not in _BANNED_CALL_NAMES, \
                    f"banned call: {f.attr} at line {node.lineno}"


def test_build_plan_preview_does_not_call_adapters(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("adapter must not be called")

    monkeypatch.setattr(workout_plan, "to_segments_args", _boom)
    monkeypatch.setattr(workout_plan, "to_detect_args", _boom)
    for kwargs in (dict(reps=2, work_distance_m=1000,
                        recovery_duration_s=180),
                   dict(reps=15, work_duration_s=60,
                        recovery_duration_s=60),
                   dict(reps=1, work_duration_s=60),
                   dict(reps=0, work_distance_m=1000,
                        work_duration_s=60)):
        payload = plan_preview.build_plan_preview(**kwargs)
        assert "payload_version" in payload
    # monkeypatch restores the originals automatically.


# ---------------------------------------------------------------- test 8

def test_no_string_parsing_or_coercion():
    p1 = plan_preview.build_plan_preview(reps="2", work_duration_s=60)
    assert p1["ok"] is False
    assert p1["fields"] is None
    assert p1["paths"] is None
    assert {"code": "wrong_type", "field": "reps",
            "severity": "error"} in p1["issues"]

    p2 = plan_preview.build_plan_preview(
        reps=1, work_duration_s=60, target_pace_s_per_km="4:05")
    assert p2["ok"] is False
    assert p2["fields"] is None
    assert p2["paths"] is None
    assert {"code": "wrong_type", "field": "target_pace",
            "severity": "error"} in p2["issues"]

    p3 = plan_preview.build_plan_preview(reps=2.0, work_duration_s=60)
    assert p3["ok"] is False
    assert p3["fields"] is None
    assert p3["paths"] is None
    assert {"code": "not_integer", "field": "reps",
            "severity": "error"} in p3["issues"]


# ---------------------------------------------------------------- test 9

@pytest.mark.parametrize("label,kwargs", JSON_CASES[:6],
                         ids=[c[0] for c in JSON_CASES[:6]])
def test_round_trip(label, kwargs):
    payload = plan_preview.build_plan_preview(**kwargs)
    rt = json.loads(json.dumps(payload, allow_nan=False))
    original = workout_plan.plan_from_fields(**kwargs).plan
    rebuilt = workout_plan.plan_from_fields(**rt["fields"]).plan
    assert rebuilt == original


# ---------------------------------------------------------------- test 10

def _public_names(module):
    return {k: v for k, v in vars(module).items()
            if not k.startswith("_")}


def test_purity_fresh_objects_and_no_module_mutation():
    kwargs = dict(reps=6, work_distance_m=800, recovery_duration_s=90,
                  warmup_duration_s=900, cooldown_distance_m=1000,
                  target_pace_s_per_km=225)
    before = _public_names(workout_plan)

    p1 = plan_preview.build_plan_preview(**kwargs)
    p2 = plan_preview.build_plan_preview(**kwargs)
    assert p1 == p2
    assert p1 is not p2

    # Mutating nested state of p1 must not affect a fresh payload.
    p1["issues"].append({"code": "x", "field": "y", "severity": "error"})
    p1["paths"]["segments"]["ignored"][0]["code"] = "tampered"
    p1["paths"]["segments"]["extra_key"] = True
    p3 = plan_preview.build_plan_preview(**kwargs)
    assert p3 == p2
    assert p3["issues"] == p2["issues"]
    assert p3["paths"] == p2["paths"]

    after = _public_names(workout_plan)
    assert set(after) == set(before)
    for name in before:
        assert after[name] is before[name], \
            f"workout_plan.{name} was replaced"


# ---------------------------------------------------------------- test 11

def _module_level_assignments(tree, target_name):
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == target_name:
                    found.append(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) \
                    and node.target.id == target_name:
                found.append(node.value)
    return found


def test_payload_version_defined_once_in_plan_preview():
    tree = ast.parse(PLAN_PREVIEW_PATH.read_text(encoding="ascii"))
    values = _module_level_assignments(tree, "PAYLOAD_VERSION")
    assert len(values) == 1, \
        f"expected exactly one module-level PAYLOAD_VERSION, got {len(values)}"
    assert isinstance(values[0], ast.Constant)
    assert values[0].value == 1
    assert type(values[0].value) is int


def test_workout_plan_has_no_version_references():
    text = WORKOUT_PLAN_PATH.read_text(encoding="ascii")
    for needle in ("PAYLOAD_VERSION", "payload_version", "plan_preview"):
        assert needle not in text, f"workout_plan.py contains {needle!r}"

    tree = ast.parse(text)
    banned = {"PAYLOAD_VERSION", "payload_version", "plan_preview"}
    offenders = [(kind, value) for kind, value in _iter_code_strings(tree)
                 if value in banned]
    assert offenders == [], f"banned references in workout_plan.py: {offenders}"


def test_workout_plan_runtime_has_no_version_attrs():
    assert not hasattr(workout_plan, "PAYLOAD_VERSION")
    assert not hasattr(workout_plan, "payload_version")
    assert not hasattr(workout_plan, "plan_preview")

    import dataclasses
    plan_fields = {f.name for f in dataclasses.fields(workout_plan.WorkoutPlan)}
    assert plan_fields == {"warmup", "block", "cooldown", "schema_version"}
    block_fields = {f.name for f in
                    dataclasses.fields(workout_plan.IntervalBlock)}
    for name in plan_fields | block_fields:
        assert "payload" not in name.lower()
        if name != "schema_version":
            assert "version" not in name.lower()
