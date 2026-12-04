"""Summarize worker phase logs and optional nvidia-smi utilization samples."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


EVENT = re.compile(r"\b(clone_phase|clone_result|clone_profile_cache|clone_playback)\s+(.+)")


def percentiles(values):
    ordered = sorted(values)
    return {"count": len(values), **{
        f"p{p}": round(ordered[math.ceil(p / 100 * len(ordered)) - 1], 2) for p in (50, 95)
    }}


def collect(logs, gpu_csv=None):
    durations = defaultdict(list)
    cache, outcomes, errors = Counter(), Counter(), Counter()
    for path in logs:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = EVENT.search(line)
                if not match:
                    continue
                event, details = match.groups()
                fields = dict(re.findall(r"(\w+)=([\w.-]+)", details))
                if event == "clone_result":
                    outcomes[fields["status"]] += 1
                    if code := fields.get("code"):
                        errors[code] += 1
                    continue
                if event == "clone_profile_cache":
                    cache[fields["result"]] += 1
                    stage = "profile_cache_" + fields["result"]
                elif event == "clone_playback":
                    stage = "playback_" + fields["profile"]
                else:
                    stage = fields["phase"]
                durations[stage].append(float(fields["duration_ms"]))
    report = {
        "duration_ms": {name: percentiles(values) for name, values in durations.items()},
        "outcomes": dict(outcomes), "errors": dict(errors), "profile_cache": dict(cache),
        "profile_hit_ratio": cache["hit"] / cache.total() if cache else None,
    }
    if gpu_csv:
        with gpu_csv.open(encoding="utf-8-sig") as stream:
            rows = [(float(mem), float(util)) for mem, util in csv.reader(stream)]
        if rows:
            report["gpu_memory_used_mib"] = percentiles([mem for mem, _ in rows])
            report["gpu_utilization_pct"] = percentiles([util for _, util in rows])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--gpu-csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.logs, args.gpu_csv), indent=2))
