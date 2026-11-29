"""Preview payload foundation for workout plans (MVP Step 2).

This module is a DATA CONTRACT only: build_plan_preview() turns the ten
workout-plan fields into a plain JSON-safe dict. It is NOT a runner-facing
preview. Still missing (deliberately not built here): the input
layer/form, text-to-number conversion, distance/time formatting (U9),
user-facing wording and French (U10), how ignored fields and placeholders
are shown to the runner, activity confirmation, delivery/transport,
analysis-path selection (U2), and echo of the runner's raw typed values.

"accepted" only means the path's translation layer would accept the plan;
it does not predict whether analysis will succeed.

payload_version is separate from the plan model: it is defined only in
this module (PAYLOAD_VERSION) and is not part of WorkoutPlan.as_fields().

The path rules below mirror the adapters in workout_plan.py but are NOT
computed by calling them; they are guarded by parity tests. If an adapter
changes, this module must change with it.

Open questions U1 to U5 and U7 to U14 remain open; this module resolves
none of them.
"""
import workout_plan

PAYLOAD_VERSION = 1


def _outcome_unsupported(code, field):
    return {"status": "unsupported",
            "unsupported": {"code": code, "field": field},
            "ignored": [],
            "placeholders": []}


def _ignored_entries(plan):
    """Ignored (code, field) entries shared by both paths, in fixed order."""
    ignored = []
    recovery = plan.block.recovery
    if (recovery is not None
            and recovery.kind is workout_plan.QuantityKind.DISTANCE):
        ignored.append({"code": "recovery_distance_not_analyzed",
                        "field": "recovery"})
    if plan.warmup is not None:
        ignored.append({"code": "warmup_not_analyzed", "field": "warmup"})
    if plan.cooldown is not None:
        ignored.append({"code": "cooldown_not_analyzed", "field": "cooldown"})
    if plan.block.target_pace_s_per_km is not None:
        ignored.append({"code": "target_pace_not_analyzed",
                        "field": "target_pace"})
    return ignored


def _segments_outcome(plan):
    """Mirror of workout_plan.to_segments_args outcome rules."""
    if plan.block.work.kind is not workout_plan.QuantityKind.DISTANCE:
        return _outcome_unsupported("work_kind_not_supported", "work")
    return {"status": "accepted",
            "unsupported": None,
            "ignored": _ignored_entries(plan),
            "placeholders": []}


def _detect_outcome(plan):
    """Mirror of workout_plan.to_detect_args outcome rules."""
    if plan.block.work.kind is not workout_plan.QuantityKind.DURATION:
        return _outcome_unsupported("work_kind_not_supported", "work")
    recovery = plan.block.recovery
    if plan.block.reps > 1:
        if recovery is None:
            return _outcome_unsupported("recovery_required", "recovery")
        if recovery.kind is workout_plan.QuantityKind.DISTANCE:
            return _outcome_unsupported("recovery_distance_not_supported",
                                       "recovery")
        return {"status": "accepted",
                "unsupported": None,
                "ignored": _ignored_entries(plan),
                "placeholders": []}
    placeholders = []
    if (recovery is None
            or recovery.kind is workout_plan.QuantityKind.DISTANCE):
        placeholders.append({"code": "rest_placeholder_zero",
                             "field": "recovery"})
    return {"status": "accepted",
            "unsupported": None,
            "ignored": _ignored_entries(plan),
            "placeholders": placeholders}


def build_plan_preview(reps=None, work_distance_m=None, work_duration_s=None,
                       recovery_distance_m=None, recovery_duration_s=None,
                       warmup_distance_m=None, warmup_duration_s=None,
                       cooldown_distance_m=None, cooldown_duration_s=None,
                       target_pace_s_per_km=None):
    """Build the preview payload dict for the ten plan fields.

    Same keyword arguments and defaults as workout_plan.plan_from_fields;
    values are passed through unchanged. No string parsing, no type
    coercion, no conversion of any kind. Returns a NEW plain dict on every
    call, with fresh nested lists/dicts.
    """
    result = workout_plan.plan_from_fields(
        reps=reps,
        work_distance_m=work_distance_m,
        work_duration_s=work_duration_s,
        recovery_distance_m=recovery_distance_m,
        recovery_duration_s=recovery_duration_s,
        warmup_distance_m=warmup_distance_m,
        warmup_duration_s=warmup_duration_s,
        cooldown_distance_m=cooldown_distance_m,
        cooldown_duration_s=cooldown_duration_s,
        target_pace_s_per_km=target_pace_s_per_km)
    plan = result.plan
    return {
        "payload_version": PAYLOAD_VERSION,
        "ok": result.ok,
        "fields": dict(plan.as_fields()) if plan is not None else None,
        "issues": [{"code": i.code, "field": i.field, "severity": i.severity}
                   for i in result.issues],
        "paths": ({"segments": _segments_outcome(plan),
                   "detect": _detect_outcome(plan)}
                  if plan is not None else None),
    }
