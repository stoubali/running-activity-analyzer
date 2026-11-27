"""Unified workout plan model (MVP Step 1).

Canonical units: metres, seconds, seconds per kilometre.
"Not provided" is represented by None, never by 0.

A plan describes warm-up (optional), one interval block (reps x work with
optional recovery between consecutive reps only -- recovery applies
reps - 1 times, never before the first or after the last rep), and
cool-down (optional). The target pace, when present, is a single value
shared by all work intervals.

Plan validity does not depend on any detector limit: the model accepts any
value inside the constants below, and detector-specific limits are reported
later by the adapters or analysis stages, not by validation.

Known limitations and open questions (not decided here):
  - U1: time-based work recorded with pauses (not decided).
  - U2: automatic detector dispatch vs runner choice (not decided).
  - U3: warm-up and cool-down detection behavior (not decided).
  - U4: analysis of distance-based recovery (not decided).
  - U5: analysis of multi-repetition workouts without prescribed recovery.
        The current time-based detector (detect.py) cannot process them:
        this is an outstanding analysis-engine limitation that Step 1 only
        reports, it does not solve it.
  - U7: target-pace comparison behavior (not decided; the model only stores
        the value).
  - U8, U13: detector minimum workable interval lengths and short distance
        repetitions (not decided).
  - U9: fractional-metre presentation (deferred to report integration).
  - U10: final user-facing wording, including French (deferred).
  - U11: report integration; absent recovery must never be presented as
        prescribed zero recovery.
  - U12, U14: legacy rest-argument validation; real FIT-file test coverage
        (deferred).
"""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

MAX_REPS = 200
MIN_DURATION_S = 1.0
MAX_DURATION_S = 86400.0
MIN_DISTANCE_M = 1.0
MAX_DISTANCE_M = 100000.0


class QuantityKind(Enum):
    DISTANCE = "distance"
    DURATION = "duration"


@dataclass(frozen=True)
class Quantity:
    kind: QuantityKind  # metres or seconds, per kind
    value: float


@dataclass(frozen=True)
class IntervalBlock:
    reps: int
    work: Quantity
    recovery: Optional[Quantity]
    target_pace_s_per_km: Optional[float]


@dataclass(frozen=True)
class WorkoutPlan:
    warmup: Optional[Quantity]
    block: IntervalBlock
    cooldown: Optional[Quantity]
    schema_version: int = 1

    def as_fields(self):
        """Dict with exactly the ten plan_from_fields kwarg names; absent -> None."""
        b = self.block

        def split(q, d_name, u_name):
            if q is None:
                return {d_name: None, u_name: None}
            if q.kind is QuantityKind.DISTANCE:
                return {d_name: q.value, u_name: None}
            return {d_name: None, u_name: q.value}

        fields = {"reps": b.reps, "target_pace_s_per_km": b.target_pace_s_per_km}
        fields.update(split(b.work, "work_distance_m", "work_duration_s"))
        fields.update(split(b.recovery, "recovery_distance_m", "recovery_duration_s"))
        fields.update(split(self.warmup, "warmup_distance_m", "warmup_duration_s"))
        fields.update(split(self.cooldown, "cooldown_distance_m", "cooldown_duration_s"))
        return fields


@dataclass(frozen=True)
class PlanIssue:
    code: str
    field: str
    severity: str  # "error" or "warning"
    message: str


@dataclass(frozen=True)
class PlanResult:
    plan: Optional[WorkoutPlan]
    issues: tuple

    @property
    def ok(self):
        return not any(i.severity == "error" for i in self.issues)


class PlanValidationError(Exception):
    """Raised by build_plan_or_raise when a plan has error-severity issues."""

    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__(self.issues)

    def __str__(self):
        return "; ".join(f"{i.field}: {i.message}" for i in self.issues)


class UnsupportedForPathError(Exception):
    """Raised by an adapter when the plan cannot feed the named analysis path."""

    def __init__(self, code, field, path, message=""):
        self.code = code
        self.field = field
        self.path = path
        self.message = message
        super().__init__(code, field, path, message)

    def __str__(self):
        return self.message if self.message else self.code


@dataclass(frozen=True)
class AdapterResult:
    args: tuple
    ignored: tuple   # tuple of (code, field) pairs
    placeholders: tuple  # tuple of (code, field) pairs


_ISSUE_MESSAGES = {
    "missing_required": "a value is required",
    "conflicting_units": "give either a distance or a duration, not both",
    "wrong_type": "expected a number",
    "not_integer": "repetitions must be a whole number",
    "not_finite": "value must be finite",
    "zero_value": "zero is not allowed; omit the field instead",
    "negative_value": "value must not be negative",
    "below_minimum": "value is below the minimum",
    "above_maximum": "value is above the maximum",
    "recovery_unused_single_rep": "recovery is not used when there is only one rep",
}


def _issue(code, field):
    return PlanIssue(code=code, field=field, severity="error",
                     message=_ISSUE_MESSAGES[code])


def _scalar_issue_code(value, *, is_reps=False, is_pace=False, quantity_kind=None):
    """First matching validation step for one supplied numeric value, or None."""
    # 1. wrong_type: bool, or not an int/float instance
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "wrong_type"
    # 2. not_integer: reps only -- ANY float, including 2.0, nan, inf
    if is_reps and isinstance(value, float):
        return "not_integer"
    # 3. not_finite: non-reps floats that are nan / inf / -inf (ints are not checked)
    if not is_reps and isinstance(value, float) and not math.isfinite(value):
        return "not_finite"
    # 4. zero_value: explicit zero is rejected, never normalised to None
    if value == 0:
        return "zero_value"
    # 5. negative_value
    if value < 0:
        return "negative_value"
    # 6./7. bounds; step 7 compares the raw value BEFORE any float() conversion
    if is_reps:
        if value > MAX_REPS:
            return "above_maximum"
    elif is_pace:
        pass  # target pace has no minimum and no maximum (deferred)
    elif quantity_kind is QuantityKind.DISTANCE:
        if value < MIN_DISTANCE_M:
            return "below_minimum"
        if value > MAX_DISTANCE_M:
            return "above_maximum"
    else:
        if value < MIN_DURATION_S:
            return "below_minimum"
        if value > MAX_DURATION_S:
            return "above_maximum"
    # 8. not_finite: target pace only -- an int that overflows float() conversion
    if is_pace and isinstance(value, int):
        try:
            if not math.isfinite(float(value)):
                return "not_finite"
        except OverflowError:
            return "not_finite"
    return None


def _resolve_interval(name, distance_value, duration_value, required=False):
    """Return (Quantity or None, PlanIssue or None) for one interval field."""
    if distance_value is None and duration_value is None:
        if required:
            return None, _issue("missing_required", name)
        return None, None
    if distance_value is not None and duration_value is not None:
        return None, _issue("conflicting_units", name)
    value = distance_value if distance_value is not None else duration_value
    kind = QuantityKind.DISTANCE if distance_value is not None else QuantityKind.DURATION
    code = _scalar_issue_code(value, quantity_kind=kind)
    if code is not None:
        return None, _issue(code, name)
    return Quantity(kind, float(value)), None


def plan_from_fields(reps=None,
                     work_distance_m=None, work_duration_s=None,
                     recovery_distance_m=None, recovery_duration_s=None,
                     warmup_distance_m=None, warmup_duration_s=None,
                     cooldown_distance_m=None, cooldown_duration_s=None,
                     target_pace_s_per_km=None):
    """Build a PlanResult from raw field values. No string parsing, no coercion.

    Validation collects ALL issues in one pass, ordered by field (reps, work,
    recovery, warmup, cooldown, target_pace), warnings last. plan is None
    whenever any error-severity issue exists; warnings never block.
    """
    issues = []

    reps_value = None
    if reps is None:
        issues.append(_issue("missing_required", "reps"))
    else:
        code = _scalar_issue_code(reps, is_reps=True)
        if code is not None:
            issues.append(_issue(code, "reps"))
        else:
            reps_value = int(reps)

    work_q, work_issue = _resolve_interval("work", work_distance_m, work_duration_s,
                                           required=True)
    if work_issue is not None:
        issues.append(work_issue)
    recovery_q, recovery_issue = _resolve_interval(
        "recovery", recovery_distance_m, recovery_duration_s)
    if recovery_issue is not None:
        issues.append(recovery_issue)
    warmup_q, warmup_issue = _resolve_interval(
        "warmup", warmup_distance_m, warmup_duration_s)
    if warmup_issue is not None:
        issues.append(warmup_issue)
    cooldown_q, cooldown_issue = _resolve_interval(
        "cooldown", cooldown_distance_m, cooldown_duration_s)
    if cooldown_issue is not None:
        issues.append(cooldown_issue)

    pace_value = None
    if target_pace_s_per_km is not None:
        code = _scalar_issue_code(target_pace_s_per_km, is_pace=True)
        if code is not None:
            issues.append(_issue(code, "target_pace"))
        else:
            pace_value = float(target_pace_s_per_km)

    if reps_value == 1 and recovery_q is not None:
        issues.append(PlanIssue(code="recovery_unused_single_rep", field="recovery",
                               severity="warning",
                               message=_ISSUE_MESSAGES["recovery_unused_single_rep"]))

    if any(i.severity == "error" for i in issues):
        return PlanResult(plan=None, issues=tuple(issues))

    block = IntervalBlock(reps=reps_value, work=work_q, recovery=recovery_q,
                          target_pace_s_per_km=pace_value)
    plan = WorkoutPlan(warmup=warmup_q, block=block, cooldown=cooldown_q)
    return PlanResult(plan=plan, issues=tuple(issues))


def build_plan_or_raise(**kwargs):
    """Like plan_from_fields, but raises PlanValidationError when not ok."""
    result = plan_from_fields(**kwargs)
    if not result.ok:
        raise PlanValidationError(result.issues)
    return result.plan


def _unsupported(code, field, path):
    return UnsupportedForPathError(code=code, field=field, path=path)


def to_segments_args(plan):
    """Translate a WorkoutPlan into segments.py main() arguments.

    Returns AdapterResult(args=(reps, target_m, planned_rest_s), ignored,
    placeholders=()). Never modifies the plan.
    """
    if plan.block.work.kind is not QuantityKind.DISTANCE:
        raise _unsupported("work_kind_not_supported", "work", "segments")
    work_value = plan.block.work.value
    target_m = int(work_value) if work_value.is_integer() else work_value
    recovery = plan.block.recovery
    planned_rest_s = (recovery.value
                      if recovery is not None and recovery.kind is QuantityKind.DURATION
                      else None)
    ignored = []
    if recovery is not None and recovery.kind is QuantityKind.DISTANCE:
        ignored.append(("recovery_distance_not_analyzed", "recovery"))
    if plan.warmup is not None:
        ignored.append(("warmup_not_analyzed", "warmup"))
    if plan.cooldown is not None:
        ignored.append(("cooldown_not_analyzed", "cooldown"))
    if plan.block.target_pace_s_per_km is not None:
        ignored.append(("target_pace_not_analyzed", "target_pace"))
    return AdapterResult(args=(plan.block.reps, target_m, planned_rest_s),
                         ignored=tuple(ignored), placeholders=())


def to_detect_args(plan):
    """Translate a WorkoutPlan into detect.py main() arguments.

    Returns AdapterResult(args=(reps, work_s, rest_s), ignored, placeholders).
    Never modifies the plan. For a single rep, a missing or distance recovery
    yields rest_s = 0.0 as an argument placeholder only -- it is NOT a
    prescribed zero recovery, and the model keeps recovery as None.
    """
    if plan.block.work.kind is not QuantityKind.DURATION:
        raise _unsupported("work_kind_not_supported", "work", "detect")
    recovery = plan.block.recovery
    ignored = []
    placeholders = []
    if plan.block.reps > 1:
        if recovery is None:
            raise _unsupported("recovery_required", "recovery", "detect")
        if recovery.kind is QuantityKind.DISTANCE:
            raise _unsupported("recovery_distance_not_supported", "recovery", "detect")
        rest_s = recovery.value
    else:
        if recovery is not None and recovery.kind is QuantityKind.DURATION:
            rest_s = recovery.value
        else:
            # Placeholder argument only; NOT a prescribed zero recovery.
            rest_s = 0.0
            placeholders.append(("rest_placeholder_zero", "recovery"))
            if recovery is not None and recovery.kind is QuantityKind.DISTANCE:
                ignored.append(("recovery_distance_not_analyzed", "recovery"))
    if plan.warmup is not None:
        ignored.append(("warmup_not_analyzed", "warmup"))
    if plan.cooldown is not None:
        ignored.append(("cooldown_not_analyzed", "cooldown"))
    if plan.block.target_pace_s_per_km is not None:
        ignored.append(("target_pace_not_analyzed", "target_pace"))
    return AdapterResult(args=(plan.block.reps, plan.block.work.value, rest_s),
                         ignored=tuple(ignored), placeholders=tuple(placeholders))
