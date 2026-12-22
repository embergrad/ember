"""Join device activity to the submitting CUDA call, including graph nodes."""

import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing


def trace_counts(path, cases, iterations):
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        for severity, text in db.execute("SELECT severity, text FROM DIAGNOSTIC_EVENT"):
            if severity >= 3 or re.search(r"dropped|lost events|overflow|truncated", text, re.I):
                raise ValueError(text)
        windows = list(db.execute("""
            SELECT coalesce(text, value), start, end FROM NVTX_EVENTS
            LEFT JOIN StringIds ON id=textId ORDER BY start"""))
        assert len(windows) == 2 * len(cases), "missing or duplicate ranges"
        # On WSL the final graph copy can have a timestamp beyond the host
        # wait. Filter by API range, never by host timestamps on GPU events.
        activity = defaultdict(list)
        for kind in ("KERNEL", "MEMSET", "MEMCPY"):
            column = "copyKind" if kind == "MEMCPY" else "NULL"
            for corr, node, duration, direction in db.execute(
                f"SELECT correlationId, graphNodeId, end-start, {column} "
                f"FROM CUPTI_ACTIVITY_KIND_{kind}"
            ):
                activity[corr].append((node, kind, duration, direction))
        calls = iter(db.execute("""
            SELECT start, end, value, correlationId, returnValue
            FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON id=nameId
            ORDER BY start"""))
        result = {}
        for name, outer, inner in zip(cases, windows[::2], windows[1::2], strict=True):
            assert outer[0] == "gpu:" + name and inner[0] == "api:" + name
            assert outer[1] <= inner[1] < inner[2] <= outer[2]
            graph = name.endswith("-graph")
            counts = Counter()
            graph_nodes = Counter()
            duration = 0
            launches = []
            for start, end, api, corr, rc in calls:
                if start < inner[1]:
                    if api == "cuGraphCreate":
                        graph_nodes.clear()
                    if api in ("cuGraphAddKernelNode", "cuGraphAddMemsetNode", "cuGraphAddMemcpyNode"):
                        graph_nodes[api[10:-4].upper()] += 1
                    continue
                if start >= inner[2]:
                    assert start < outer[2], (name, api)
                    if api in ("cuCtxGetCurrent", "cuStreamIsCapturing"):
                        continue
                    assert api == "cuStreamSynchronize" and not rc, (name, api)
                    break
                assert end <= inner[2]
                if "Synchronize" in api or "WaitValue" in api:
                    counts["waits"] += 1
                if "BeginCapture" in api or "GraphInstantiate" in api or "GraphCreate" in api:
                    counts["captures"] += 1
                if api.startswith("cuGraphLaunch"):
                    expected = graph_nodes
                    counts["graphs"] += 1
                elif api.startswith("cuLaunchKernel"):
                    expected = {"KERNEL": 1}
                elif api.startswith("cuMemset"):
                    expected = {"MEMSET": 1}
                elif api.startswith("cuMemcpy"):
                    expected = {"MEMCPY": 1}
                else:
                    assert corr not in activity, (name, api)
                    continue
                events = activity[corr]
                observed = Counter(event[1] for event in events)
                assert not rc and observed == expected, (name, corr, observed, expected)
                if graph:
                    launches.append({node for node, *_ in events})
                    assert None not in launches[-1] and len(launches[-1]) == len(events)
                counts.update(observed)
                for _, kind, ns, direction in events:
                    if kind == "KERNEL":
                        assert ns > 0
                        duration += ns
                    elif kind == "MEMCPY":
                        counts[f"copy_kind_{direction}"] += 1
            else:
                raise ValueError(f"{name}: missing boundary synchronization")
            if graph:
                assert len(launches) == iterations and all(nodes == launches[0] for nodes in launches)
            assert counts["KERNEL"] and all(v % iterations == 0 for v in counts.values()), (name, counts)
            result[name] = (dict(counts), duration, outer[2] - outer[1])
        return result
