"""Reduce two independent CE sessions. No wall-time threshold or pooled veto."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles


def distribution(values):
    q1, _, q3 = quantiles(values, method="inclusive")
    fence = 1.5 * (q3 - q1)
    return dict(median=median(values), low=min(values), high=max(values),
                iqr=q3 - q1, outliers=[i for i, x in enumerate(values, 1)
                                       if x < q1 - fence or x > q3 + fence])


def summarize(pairs):
    result = {}
    for field in ("device_ns", "wall_ns"):
        a, b = zip(*[(p["baseline"][field], p["candidate"][field]) for p in pairs])
        result[field] = dict(baseline=distribution(a), candidate=distribution(b),
                             paired_pct=distribution([100 * (y / x - 1) for x, y in zip(a, b)]))
    return result


def report(paths, control):
    sessions = [json.loads(p.read_text()) for p in paths]
    assert [s["session"] for s in sessions] == [1, 2]
    first, second = sessions
    assert first["settings"] == second["settings"]
    assert first["job"] != second["job"]
    assert first["cases"].keys() == second["cases"].keys()
    settings = first["settings"]
    assert settings["control"] == (control is None)
    if control:
        assert control["settings"]["control"]
        for field in ("baseline", "worker", "hardware", "iterations", "warmup"):
            assert settings[field] == control["settings"][field], field
    cases = {}
    for case in first["cases"]:
        a, b = [s["cases"][case] for s in sessions]
        assert len(a) == len(b) >= 5 and len(a) + len(b) >= 10
        assert [p["first"] for p in a + b] == ["baseline", "candidate"] * len(a)
        baseline = a[0]["baseline"]
        for pair in a + b:
            for arm in ("baseline", "candidate"):
                trial = pair[arm]
                assert trial["bits"] == baseline["bits"], case
                assert trial["counts"] == a[0][arm]["counts"], case
        stats = [summarize(p) for p in (a, b)]
        medians = [s["device_ns"]["paired_pct"]["median"] for s in stats]
        if not control:
            verdict = "resolved" if all(abs(x) < 3 for x in medians) else "inconclusive"
        elif control["cases"][case]["verdict"] != "resolved":
            verdict = "inconclusive"
        elif min(medians) > 3:
            verdict = "hold"
        elif max(medians) > 3 or any(abs(x - 3) <= 0.25 for x in medians):
            verdict = "repeat"
        else:
            verdict = "within ceiling"
        cases[case] = dict(verdict=verdict, sessions=stats, pooled=summarize(a + b), pairs=a + b)
        print(case, verdict)
    return dict(settings=settings, jobs=[s["job"] for s in sessions], cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs=2, type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.sessions, json.loads(args.control.read_text()) if args.control else None)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    if any(c["verdict"] == "hold" for c in result["cases"].values()):
        raise SystemExit("Investigate the repeatable device regression before release")
