import copy

from segments import distance_disagreement, distance_readings


def seg(distance_m, dist_speed_m, est_distance_m):
    return {"distance_m": distance_m, "dist_speed_m": dist_speed_m,
            "est_distance_m": est_distance_m}


def test_example_returns_dict():
    assert distance_readings(seg(842, 778, 1091)) == {
        "gps_m": 842.0, "speed_m": 778.0, "laps_m": 1091.0}


def test_close_readings_return_none():
    assert distance_readings(seg(300, 297, 297)) is None


def test_threshold_is_strict():
    assert distance_readings(seg(800, None, 1000)) is None   # exactly 20%
    assert distance_readings(seg(799, None, 1000)) is not None


def test_missing_reading_appears_as_none():
    assert distance_readings(seg(800, 500, None)) == {
        "gps_m": 800.0, "speed_m": 500.0, "laps_m": None}


def test_zero_reading_is_ignored_and_shown_as_none():
    assert distance_readings(seg(0, 500, 900)) == {
        "gps_m": None, "speed_m": 500.0, "laps_m": 900.0}


def test_single_reading_returns_none():
    assert distance_readings(seg(500, None, None)) is None


def test_input_dict_is_not_changed():
    s = seg(842, 778, 1091)
    before = copy.deepcopy(s)
    distance_readings(s)
    assert s == before


def test_parity_with_distance_disagreement():
    varied = [
        seg(842, 778, 1091), seg(300, 297, 297), seg(800, None, 1000),
        seg(799, None, 1000), seg(800, 500, None), seg(0, 500, 520),
        seg(500, None, None), seg(None, 300, 900), seg(100, 100, 100),
        seg(1000, 800, 700), seg(700, 900, None), seg(None, None, 400),
        seg(400, 400, 400), seg(1, 2, 3), seg(10, None, 13),
        seg(13, None, 10), seg(500, 500, 800), seg(800, 500, 500),
        seg(None, 0, 0), seg(-5, 100, 120),
    ]
    for s in varied:
        assert (distance_disagreement(s, "rep 1") is None) == (
            distance_readings(s) is None), s
