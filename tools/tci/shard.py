"""Pack the collected tests into shards that take equally long, from the times main
recorded. A shard runs a few test files at a time, each in a lane of its own, and
the tests marked serial with none beside them. How long a shard takes follows how
far its run is when it is planned, and the queues of the machines that can run it:
its shards go to the first of them, and to the others where jobs wait long for it."""

from __future__ import annotations

import gzip
import heapq
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import argparse

# The jobs that wait for a machine: torchci's query queued_jobs_aggregate, which counts
# a job while its state is `queued`. Not queued_jobs_by_label, of HUD's metrics page:
# for the machines that start a job in a container it also counts jobs that run.
QUEUES = "https://hud.pytorch.org/api/clickhouse/queued_jobs_aggregate?parameters="
# Of the organization, of the last day, and also the jobs that only just wait.
ASKED = {"queuedThresholdMinutes": 0, "maxAgeDays": 1, "orgs": ["pytorch"], "repo": ""}
# A machine for which no job has waited longer than these seconds is free.
FREE = 300
# The first machine of a list keeps its jobs until one has waited longer than these
# seconds for it: an empty queue elsewhere says that nobody waits there, not that
# machines are handed out there.
LEAVE = 900
# What the ARC clusters say of each of their scale sets (named by its machine and five
# more characters): the runners it may have, which follows the jobs that are there
# for it. A cluster that hands out machines lets some scale set have runners. One
# that lets none have any hands none out: it is drained for maintenance
# (pytorch/ci-infra, osdc-drain.yml), or no job is there, and the two look the same.
# In Grafana's Prometheus, for a job that has a token for it.
GRAFANA = "https://pytorchci.grafana.net/api/datasources/proxy/uid/grafanacloud-prom"
SERIES = "sum by (cluster, name) (gha_capacity_advertised_max_runners)"
RUNNERS = GRAFANA + "/api/v1/query?query=" + urllib.parse.quote(SERIES)
# Allowed for when shards are sized to end by a time: the seconds a job takes to get
# to its first test, and how much longer than planned the slowest shard takes.
SETUP, OVER = 300, 1.15


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tests", required=True, help="the list that collect wrote")
    parser.add_argument("--output", required=True, help="JSON plan to write")
    times = "seconds per test on main where the shards run: a file of tools/tci/times"
    parser.add_argument("--times", required=True, help=times)
    parser.add_argument("--target", type=float, default=1200, help="seconds per shard")
    queue = (
        "types of machine that can run the shards, in order of preference and with a "
        "space between them: the shards go to the first, unless jobs have waited long "
        "for it: then in turn to the others that are free, else all to the one for "
        "which jobs have waited least. They are then sized to end by --goal, from half "
        "of --target to one and a half times it, and no shorter than --target where "
        "their machine is not free. Where the queues cannot be read: the first type. "
        "Where they or the start of the run cannot: --target. A type whose clusters "
        "hand out no machine, as during maintenance, is passed over: Grafana says "
        "it, to GRAFANA_TOKEN. Without its answer: the first type"
    )
    parser.add_argument("--queue", metavar="MACHINES", help=queue)
    goal = "seconds after the start of the run by which the shards of --queue end"
    parser.add_argument("--goal", type=float, default=3000, help=goal)
    # 3 as on main, whose times were recorded with that many (NUM_PROCS).
    at_once = "test files that a shard runs at a time"
    parser.add_argument("--at-once", type=int, default=3, help=at_once)
    parser.add_argument("--max-shards", type=int, default=256, help="GitHub's limit")
    matrix = (
        "FILE NAME FIELDS...: append to FILE what the jobs of a GitHub matrix that run "
        "the shards go by: `NAME=<a JSON list>`, of each shard its number as `shard` "
        "and as `tester` the machine of --queue that runs it. Each of FIELDS is a JSON "
        "object, what a workflow has for the build and for these tests: a field that "
        "the reports of the tests have too (os, cpu_architecture, accelerator, ...) "
        "must say what collect found"
    )
    parser.add_argument("--matrix", nargs="+", metavar="ARG", help=matrix)


def minutes(seconds: float) -> str:
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A token goes to the host it is for and no further: an answer that points to
    another address is an error."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def read(url: str, headers: dict[str, str]) -> Any:
    """What `url` answers, as JSON, to a request with `headers`."""
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as answer:
        return json.load(answer)


def queues(machines: list[str]) -> tuple[dict[str, float], dict[str, int]]:
    """For each of `machines`, in their order: the seconds that the job longest in
    its queue has waited, and the jobs in that queue. Zero where none is queued."""
    token = os.environ.get("HUD_API_TOKEN")
    url = QUEUES + urllib.parse.quote(json.dumps(ASKED | {"runnerLabels": machines}))
    rows = read(url, {"x-hud-internal-bot": token} if token else {})
    if not isinstance(rows, list):
        raise ValueError("no list of rows")
    waits, jobs = dict.fromkeys(machines, 0.0), dict.fromkeys(machines, 0)
    for row in rows:
        machine = row["runner_label"]
        if machine in waits:
            wait = 60.0 * float(row["max_queue_time_minutes"])
            waits[machine] = max(waits[machine], wait)
            jobs[machine] += int(row["num_queued_jobs"])
    return waits, jobs


def waiting(jobs: int, wait: float) -> str:
    """In words: a queue of `jobs`, the longest in it for `wait` seconds."""
    return f"{jobs} waiting, the longest {minutes(wait)}" if jobs else "no job waits"


def closed(machines: list[str]) -> tuple[set[str] | None, str]:
    """Those of `machines` that take no job now: no cluster that has them lets a
    scale set have a runner. Not a machine that no cluster has. None where that
    cannot be read, and why: it is then not known which of them take jobs."""
    token = os.environ.get("GRAFANA_TOKEN")
    if not token:
        return None, "the runners: not read (no GRAFANA_TOKEN)"
    # By cluster: the runners its scale sets may have. By machine: its clusters.
    may: dict[str, float] = {}
    clusters: dict[str, set[str]] = {}
    try:
        answer = read(RUNNERS, {"Authorization": f"Bearer {token}"})
        for row in answer["data"]["result"]:
            cluster, name = row["metric"]["cluster"], row["metric"]["name"]
            may[cluster] = may.get(cluster, 0.0) + float(row["value"][1])
            clusters.setdefault(name.rsplit("-", 1)[0], set()).add(cluster)
    except urllib.error.HTTPError as error:
        return None, f"the runners: no answer (HTTP {error.code})"
    except Exception as error:  # whatever it is: as without the reading
        # Its kind, not its text: an error about a header has the token in it.
        return None, f"the runners: no answer ({type(error).__name__})"
    if not may:
        return None, "the runners: no answer (no scale set)"
    has = {m: clusters[m] for m in machines if m in clusters}
    return {m for m, of in has.items() if not any(may[c] for c in of)}, ""


def pick(waits: dict[str, float], shut: set[str] | None) -> list[str]:
    """Of the machines of `waits`, which are in order of preference, those to use:
    the first, unless jobs have waited longer than LEAVE for it. Then the others
    that are free, else the one for which jobs have waited least. None of `shut`,
    which take no job, unless all are. The first alone where `shut` is None: an
    empty queue does not say that a machine takes jobs."""
    if shut is None:
        return list(waits)[:1]
    waits = {m: wait for m, wait in waits.items() if m not in shut} or waits
    first, *others = waits
    if waits[first] <= LEAVE:
        return [first]
    free = [machine for machine in others if waits[machine] <= FREE]
    return free or [min(waits, key=waits.__getitem__)]


def since_start() -> float:
    """Seconds since the run of the workflow that this job is part of started."""
    names = ("GITHUB_API_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    api, repository, run = (os.environ[name] for name in names)
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    started = read(f"{api}/repos/{repository}/actions/runs/{run}", headers)
    started = datetime.fromisoformat(started["run_started_at"])
    return time.time() - started.timestamp()


def mean_seconds(classes: list[dict[str, Any]], default: float) -> float:
    """Mean time of the tests of some classes of the times file."""
    count = sum(c["others"] + len(c["tests"]) for c in classes)
    total = sum(c["others_seconds"] + sum(c["tests"].values()) for c in classes)
    return total / count if count else default


def seconds_per_test(
    classes: dict[str, Any], default: float, tests: list[str]
) -> dict[str, float]:
    """The time main recorded for each test of a file. A test without one gets the
    mean of the short tests of its class, else of the file, else `default`."""
    file_mean = mean_seconds(list(classes.values()), default)
    seconds = {}
    for test in tests:
        # Class::test_name[parameters]; main files a test under its innermost class.
        head, bracket, parameters = test.partition("[")
        *outer, name = head.split("::")
        name += bracket + parameters
        cls = classes.get(outer[-1] if outer else "")
        if cls is None:
            seconds[test] = file_mean
        elif name in cls["tests"]:
            seconds[test] = cls["tests"][name]
        elif cls["others"]:
            seconds[test] = cls["others_seconds"] / cls["others"]
        else:
            seconds[test] = file_mean
    return seconds


def pack(
    beside: dict[str, tuple[float, dict[str, float]]],
    alone: dict[str, tuple[float, dict[str, float]]],
    target: float,
    at_once: int,
    max_shards: int,
) -> list[dict[str, Any]]:
    """`beside` maps a test file to the seconds it takes to load and the seconds of
    each of its tests that run beside those of other files; `alone` has the same for
    its tests that run with none beside them. A shard runs the latter one after the
    other, then `at_once` lanes of the former side by side. Returns the shards:
    `seconds`, `alone` and `lanes`, where a file has the tests that the shard runs of
    it, or None for all of them. One piece of a file that is in pieces has them as
    {"and_unnamed": tests}: it also runs the tests of the file that no piece names."""
    # What runs alone takes all the lanes of its shard.
    groups = [(file, *beside[file], 1) for file in beside]
    groups += [(file, *alone[file], at_once) for file in alone]
    work = [sum(tests.values()) for _, _, tests, _ in groups]
    budget = target
    for _ in range(10):
        # Tests that do not fit in a lane are cut, and every piece loads the file
        # again. That moves the total, and with it the size of a shard.
        rooms = [max(budget - load, budget / 2) for _, load, _, _ in groups]
        fit = [math.ceil(seconds / room) for seconds, room in zip(work, rooms)]
        pieces = [max(1, min(len(g[2]), n)) for g, n in zip(groups, fit)]
        takes = [(w + n * g[1]) * g[3] for g, w, n in zip(groups, work, pieces)]
        shards = min(max_shards, max(1, math.ceil(sum(takes) / (target * at_once))))
        if abs(sum(takes) / (shards * at_once) - budget) < 1:
            break
        budget = sum(takes) / (shards * at_once)

    # (seconds, file, its tests or None for all of the file's, whether they run alone)
    units: list[tuple[float, str, list[str] | None, bool]] = []
    for (file, load, tests, width), seconds, n in zip(groups, work, pieces):
        if n == 1:
            every = (file in beside) != (file in alone)
            units.append(
                (load + seconds, file, None if every else list(tests), width > 1)
            )
            continue
        # Longest test first, each into the piece with the least so far.
        parts: list[tuple[float, int, list[str]]]
        parts = [(0.0, i, []) for i in range(n)]
        for test in sorted(tests, key=lambda test: -tests[test]):
            so_far, i, names = heapq.heappop(parts)
            names.append(test)
            heapq.heappush(parts, (so_far + tests[test], i, names))
        units += [(load + s, file, names, width > 1) for s, _, names in parts if names]
    units.sort(key=lambda unit: -unit[0])

    plan: list[dict[str, Any]]
    plan = [{"alone": {}, "lanes": [{} for _ in range(at_once)]} for _ in range(shards)]

    def put(into: dict[str, list[str] | None], unit: Any) -> float:
        seconds, file, tests_of_piece, _ = unit
        earlier_piece = into.get(file)
        if earlier_piece is None or tests_of_piece is None:
            into[file] = tests_of_piece
            return seconds
        # Two pieces of one file that run one after the other load the file once.
        earlier_piece += tests_of_piece
        return seconds - (beside.get(file) or alone[file])[0]

    # Longest first. What runs alone fills one shard after the other, so that the
    # lanes of the other shards keep their whole length for the largest pieces.
    starts = [0.0] * shards
    for unit in units:
        if unit[3]:
            fits = [i for i in range(shards) if starts[i] + unit[0] <= budget]
            i = fits[0] if fits else starts.index(min(starts))
            starts[i] += put(plan[i]["alone"], unit)
    # The others each go to the lane with the least so far. A lane starts when what
    # runs alone in its shard ends.
    lanes = [(start, i, k) for i, start in enumerate(starts) for k in range(at_once)]
    heapq.heapify(lanes)
    for unit in units:
        if not unit[3]:
            so_far, i, k = heapq.heappop(lanes)
            heapq.heappush(lanes, (so_far + put(plan[i]["lanes"][k], unit), i, k))
    for i, shard in enumerate(plan):
        shard["seconds"] = round(max(end for end, j, _ in lanes if j == i))
    # A test can exist where the tests run and not where they were listed: a GPU has
    # tests that an older one lacks. So one piece of each file that is in pieces
    # runs what no piece names too: one in a lane, if the file has a piece there.
    places = [lane for shard in plan for lane in shard["lanes"]]
    places += [shard["alone"] for shard in plan]
    unnamed: set[str] = set()
    for place in places:
        for file, tests in place.items():
            if tests is not None and file not in unnamed:
                place[file] = {"and_unnamed": tests}
                unnamed.add(file)
    # A test that cannot be cut can leave a shard with nothing: no job for it.
    full = [shard for shard in plan if shard["alone"] or any(shard["lanes"])]
    return full or plan[:1]


def run(args: argparse.Namespace) -> None:
    with gzip.open(args.tests, "rt") as f:
        collected = json.load(f)
    times = json.loads(Path(args.times).read_text())
    source, on_main = times["source"], times["files"]
    classes = [cls for file in on_main.values() for cls in file.values()]
    default = mean_seconds(classes, 0)
    # The first configuration is the one of the jobs that run the shards.
    first = source["configurations"][0]["environment"]
    # The tests of a device exist only where there is one.
    if first["device_count"] and not collected["environment"]["device_count"]:
        sys.exit(f"the times are for {first['device_name']}: collect found no device")
    # What the workflow says of the environment is what its jobs are named by.
    given = [json.loads(fields) for fields in (args.matrix or ())[2:]]
    fields = {k: v for one in given for k, v in one.items() if not isinstance(v, list)}
    found = collected["environment"]
    wrong = {f: found[f] for f in fields.keys() & found.keys() if fields[f] != found[f]}
    if wrong:
        sys.exit(f"the fields of the workflow say otherwise: collect found {wrong}")

    results = {file: r for file, r in collected["files"].items() if r["tests"]}
    # A file's seconds are those of its listing, by a fork that found torch imported.
    # A run starts a process of its own for it: collect timed how long one takes.
    start = collected["start"]
    # The tests marked serial run alone, the others beside those of other files.
    beside: dict[str, tuple[float, dict[str, float]]] = {}
    alone: dict[str, tuple[float, dict[str, float]]] = {}
    for file, r in results.items():
        recorded = on_main.get(f"test/{file}", {})
        seconds = seconds_per_test(recorded, default, r["tests"])
        marked = set(r.get("serial", ()))
        load = r["seconds"] + start
        # A test of a file marked subprocess has a process of its own, which loads
        # the file again.
        each = load if r.get("subprocess") else 0
        # In the order of the list, so that the same list gives the same plan.
        for tests, serial in ((beside, False), (alone, True)):
            kept = {t: seconds[t] + each for t in r["tests"] if (t in marked) == serial}
            if kept:
                tests[file] = (load, kept)
    # A run ends with the last of its environments, and the others gain nothing by
    # ending sooner: a shard is as long as lets its job end by the goal, counted from
    # the start of the run, after the job's way to its tests. So an environment has
    # the fewest shards that end it in time, from half of the usual length to one
    # and a half times it. Where jobs have waited for the machine that runs them, more
    # shards would only wait with them: a shard is then no shorter than usual.
    target, said = args.target, ""
    # The machines that can run the shards, and those that do: the first, unless jobs
    # have waited long for it. Then in turn the others that are free, else the one
    # for which jobs have waited least. The first where no queue can be read.
    machines = str(args.queue or "").split()
    # Not one that takes no job: where the queues cannot be read, the first that does.
    shut, note = closed(machines) if machines else (None, "")
    testers = pick(dict.fromkeys(machines, 0.0), shut) if machines else []
    waits, jobs = dict[str, float](), dict[str, int]()
    if machines:
        asked = "the queues"
        try:
            waits, jobs = queues(machines)
            testers = pick(waits, shut)
            wait = waits[testers[0]]
            asked = "the start of the run"
            late = since_start()
            left = (args.goal - late - SETUP) / OVER
            shortest = target if wait > FREE else target / 2
            target = min(max(left, shortest), target * 1.5)
            said = f"the run started {minutes(late)} ago"
        except urllib.error.HTTPError as error:
            said = f"{asked}: no answer (HTTP {error.code})"
        except Exception as error:  # whatever it is: the usual length
            # Its kind, not its text: an error about a header has the token in it.
            said = f"{asked}: no answer ({type(error).__name__})"
    shards = pack(beside, alone, target, args.at_once, args.max_shards)
    # The files marked subprocess: `run` launches them with --subprocess.
    apart = [file for file, r in results.items() if r.get("subprocess")]
    plan = {"times": source, "subprocess": apart, "shards": shards, "target": target}
    # The -m expression the tests were listed with: `run` gives it to every file.
    plan["markers"] = collected["markers"]
    Path(args.output).write_text(json.dumps(plan))
    if args.matrix:
        entries = []
        for n in range(len(shards)):
            tester = {"tester": testers[n % len(testers)]} if testers else {}
            entries.append({"shard": n, **tester})
        with open(args.matrix[0], "a") as f:
            f.write(f"{args.matrix[1]}={json.dumps(entries)}\n")

    print(
        f"times: {source['table']} on {source['ran_on']}, last {source['window']}, "
        f"fetched {source['fetched_at']}"
    )
    # A test that the first configuration does not run on main has the time of a
    # later one.
    if collected["environment"] != first:
        print(f"  they are for {first}")
        print(f"  the tests were collected on {collected['environment']}")
    unknown = [file for file in results if f"test/{file}" not in on_main]
    print(
        f"{sum(len(r['tests']) for r in results.values())} tests in {len(results)} files; "
        f"no time on main for the {sum(len(results[file]['tests']) for file in unknown)} "
        f"tests of {len(unknown)} files"
    )
    folders = Counter(file.split("/")[0] if "/" in file else "." for file in unknown)
    if folders:
        print("  by folder: " + ", ".join(f"{d} {n}" for d, n in folders.most_common()))
    if machines:
        print(f"{said}: shards of {minutes(target)}")
        if note:
            print(f"{note}: the first machine only")
        for machine in machines:
            mine = sum(testers[n % len(testers)] == machine for n in range(len(shards)))
            queue = "not read"
            if machine in waits:
                queue = waiting(jobs[machine], waits[machine])
            if shut and machine in shut:
                queue += ", takes no job now"
            print(f"  {machine}: {queue}: {mine} shards")
    parts = [part for shard in shards for part in (shard["alone"], *shard["lanes"])]
    cut = Counter(file for part in parts for file, tests in part.items() if tests)
    seconds = [shard["seconds"] for shard in shards]
    print(
        f"{len(shards)} shards of {minutes(min(seconds))} to {minutes(max(seconds))}, "
        f"{args.at_once} files at a time; "
        f"{len(cut)} files cut into {sum(cut.values())} pieces"
    )
    marked_tests = sum(len(tests) for _, tests in alone.values())
    by_itself = sum(load + sum(tests.values()) for load, tests in alone.values())
    print(
        f"{marked_tests} tests of {len(alone)} files are marked serial and run "
        f"alone: {minutes(by_itself)}"
    )
    own = sum(len(results[file]["tests"]) for file in apart)
    print(f"{own} tests of {len(apart)} files are marked subprocess: a process each")
