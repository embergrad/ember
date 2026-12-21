#!/usr/bin/python3 -I
"""One verification queue for the shared WSL machine and its single GPU.

Every test, `import ember`, docs build, example, smoke check, trace, pilot
and benchmark on this machine runs as a queued job. Threads submit jobs;
the Integration owner alone dispatches them. Compile-only builds run directly
under the shared build lock.

Locks live in $HOME/.local/state/ember and are never deleted:

  verify.lock  every job holds `flock -n -x` for its whole lifetime
  build.lock   standalone builds hold `flock -n -s`; timed jobs take
               verify exclusive, then build exclusive, before warm-up

The locks are taken with flock(1) without -o, so every child inherits them
and a surviving worker keeps the queue blocked until it is found and killed.

  ember-queue submit --by NAME --title TEXT --worktree DIR --rev REV \\
      --toolchain LABEL [--kind check|timed] [--gpu masked|visible] \\
      [--release alpha|sdk|stable|other] [--after ID]... [--prepare CMD] \\
      [--in-place] [--link REL]... [--env K=V]... [--timeout MIN] -- CMD
  ember-queue status [ID]      queue table, or one job's record
  ember-queue log ID [-n N]    tail of a job's log
  ember-queue cancel ID        drop a queued job
  ember-queue build [--worktree DIR] -- CMD    compile-only, shared build lock
  ember-queue run [--loop]     dispatcher (Integration only)

Jobs run under the skip gate: EMBER_REQUIRE_GPU follows --gpu (1 for
visible, 0 for masked) and EMBER_REQUIRE_TORCH defaults to 1; pass
--env EMBER_REQUIRE_TORCH=0 or --env EMBER_OPTIM_TEST=1 to change the rest.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(os.environ.get("EMBER_QUEUE_STATE", Path.home() / ".local/state/ember"))
VERIFY_LOCK = STATE / "verify.lock"
BUILD_LOCK = STATE / "build.lock"
PAUSED = STATE / "build.paused"
QUEUE = STATE / "queue"
RESULTS = STATE / "results"
TREES = STATE / "trees"
CACHE = STATE / "cache"
BUILDS = STATE / "builds"

BUSY = 254  # flock -E code for "lock busy"; distinct from command failures
RELEASES = {"alpha": 1, "sdk": 2, "stable": 3, "other": 9}
FINAL = {"passed", "failed", "blocked", "cancelled", "interrupted"}
SELF = Path(__file__).resolve()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def setup_state() -> None:
    for d in (QUEUE, RESULTS, TREES, CACHE, BUILDS):
        d.mkdir(parents=True, exist_ok=True)
    for lock in (VERIFY_LOCK, BUILD_LOCK):
        lock.touch(exist_ok=True)


class Mutex:
    """Short critical section for job records only. Not a verification lock."""

    def __enter__(self):
        self.fd = os.open(QUEUE / ".mutex", os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        os.close(self.fd)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_job(job_id: str) -> dict:
    path = QUEUE / f"{job_id}.json"
    if not path.exists():
        sys.exit(f"ember-queue: no job {job_id}")
    return json.loads(path.read_text())


def save_job(job: dict) -> None:
    write_json(QUEUE / f"{job['id']}.json", job)


def update_job(job_id: str, **fields) -> dict:
    with Mutex():
        job = load_job(job_id)
        job.update(fields)
        save_job(job)
    return job


def all_jobs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(QUEUE.glob("j*.json"))]


def git(cwd, *args, check=True) -> str:
    out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if check and out.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def tracked_state(tree) -> tuple[str, str]:
    """HEAD and a hash of tracked modifications (empty string when clean)."""
    head = git(tree, "rev-parse", "HEAD")
    diff = subprocess.run(
        ["git", "-C", str(tree), "diff", "HEAD", "--binary"], capture_output=True
    ).stdout
    return head, (hashlib.sha256(diff).hexdigest() if diff else "")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- submit


def cmd_submit(a) -> None:
    setup_state()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        sys.exit("ember-queue: give the command after --")
    command = command[0] if len(command) == 1 else shlex.join(command)
    worktree = Path(a.worktree).resolve()
    rev = git(worktree, "rev-parse", "--verify", f"{a.rev}^{{commit}}")
    repo = Path(git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    repo_name = (repo.parent if repo.name == ".git" else repo).name
    if a.release not in RELEASES:
        sys.exit(f"ember-queue: --release must be one of {', '.join(RELEASES)}")
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", a.toolchain):
        sys.exit("ember-queue: --toolchain must be a plain label such as stock-1.2.0")
    env = {}
    for item in a.env:
        key, sep, value = item.partition("=")
        if not sep:
            sys.exit(f"ember-queue: --env needs K=V, got {item}")
        env[key] = value
    for reserved in (
        "EMBER_QUEUE_JOB", "EMBER_QUEUE_RESULTS", "MODULAR_CACHE_DIR", "CUDA_VISIBLE_DEVICES",
        "EMBER_REQUIRE_GPU",
    ):
        if reserved in env:
            sys.exit(f"ember-queue: {reserved} is set by the queue")
    if a.in_place:
        head, dirty = tracked_state(worktree)
        if head != rev or dirty:
            sys.exit("ember-queue: --in-place needs the worktree at REV with no tracked changes")
    with Mutex():
        for dep in a.after:
            load_job(dep)
        counter = QUEUE / ".counter"
        n = int(counter.read_text()) + 1 if counter.exists() else 1
        counter.write_text(str(n))
        job = {
            "id": f"j{n:04d}",
            "by": a.by,
            "title": a.title,
            "repo": repo_name,
            "worktree": str(worktree),
            "rev": rev,
            "toolchain": a.toolchain,
            "kind": a.kind,
            "gpu": a.gpu,
            "release": a.release,
            "after": a.after,
            "prepare": a.prepare,
            "in_place": a.in_place,
            "links": a.link,
            "env": env,
            "timeout_min": a.timeout,
            "command": command,
            "state": "queued",
            "submitted": now(),
        }
        save_job(job)
    print(f"{job['id']} queued; results in {RESULTS / job['id']}")


# ---------------------------------------------------------------- status


def cmd_status(a) -> None:
    setup_state()
    if a.id:
        job = load_job(a.id)
        print(json.dumps(job, indent=2, sort_keys=True))
        meta = RESULTS / a.id / "meta.json"
        if meta.exists():
            print(f"\nmeta: {meta}")
        return
    jobs = all_jobs()
    if not a.all:
        jobs = [j for j in jobs if j["state"] not in FINAL] + [
            j for j in jobs if j["state"] in FINAL
        ][-15:]
    paused = ", build admission paused" if PAUSED.exists() else ""
    fd = os.open(STATE / "dispatcher.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        dispatcher = "dispatcher stopped"
    except BlockingIOError:
        dispatcher = "dispatcher running"
    os.close(fd)
    print(f"queue {STATE} ({dispatcher}{paused})")
    for j in jobs:
        print(
            f"{j['id']}  {j['state']:<11} {j['release']:<6} {j['kind']:<5} "
            f"{j['gpu']:<7} {j['toolchain']:<18} {j['repo']}@{j['rev'][:10]}  "
            f"{j['by']}: {j['title']}"
        )


def cmd_log(a) -> None:
    log = RESULTS / a.id / "log.txt"
    if not log.exists():
        sys.exit(f"ember-queue: {a.id} has no log yet")
    lines = log.read_text(errors="replace").splitlines()
    print("\n".join(lines[-a.n :]))


def cmd_cancel(a) -> None:
    with Mutex():
        job = load_job(a.id)
        if job["state"] != "queued":
            sys.exit(f"ember-queue: {a.id} is {job['state']}; only queued jobs can be cancelled")
        job.update(state="cancelled", finished=now())
        save_job(job)
    print(f"{a.id} cancelled")


# ---------------------------------------------------------------- build


def cmd_build(a) -> None:
    """Compile-only work. Anything that runs code or tests must be queued."""
    setup_state()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        sys.exit("ember-queue: give the build command after --")
    command = command[0] if len(command) == 1 else shlex.join(command)
    if PAUSED.exists():
        print("ember-queue: build admission is paused for a timed job; retry later", file=sys.stderr)
        sys.exit(75)
    log = BUILDS / f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    env = dict(os.environ, EMBER_QUEUE_BUILD="1", MAKEFLAGS="-j1")
    print(f"build log: {log}", file=sys.stderr)
    with open(log, "w") as f:
        f.write(f"# {now()} cwd={Path(a.worktree).resolve()}\n# {command}\n")
        f.flush()
        proc = subprocess.Popen(
            ["flock", "-n", "-E", str(BUSY), "-s", str(BUILD_LOCK), "bash", "-o", "pipefail", "-c", command],
            cwd=a.worktree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            f.write(line.decode(errors="replace"))
        rc = proc.wait()
    if rc == BUSY:
        print("ember-queue: build lock is held by a timed job; retry later", file=sys.stderr)
        sys.exit(75)
    sys.exit(rc)


# ---------------------------------------------------------------- dispatch


def survivors(job_id: str) -> list[tuple[int, str]]:
    """Processes that still carry this job's marker (or any marker if job_id is empty)."""
    found = []
    needle = f"EMBER_QUEUE_JOB={job_id}".encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            env = (proc / "environ").read_bytes().split(b"\0")
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(e == needle if job_id else e.startswith(b"EMBER_QUEUE_JOB=") for e in env):
            found.append((int(proc.name), cmd.strip()))
    return found


def reap(job_id: str) -> list[str]:
    left = survivors(job_id)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, _ in left:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(2)
        if not survivors(job_id):
            break
    return [f"{pid} {cmd}" for pid, cmd in left]


def resolve_tree(job: dict) -> Path:
    """The frozen source tree for a job: in place, or a detached snapshot per repo, revision and toolchain."""
    if job["in_place"]:
        return Path(job["worktree"])
    tree = TREES / f"{job['repo']}-{job['rev'][:12]}-{job['toolchain']}"
    record = TREES / f"{tree.name}.json"
    if record.exists():
        prev = json.loads(record.read_text())
        if prev.get("prepare") != job["prepare"]:
            raise RuntimeError(
                f"snapshot {tree.name} was prepared with {prev.get('prepare')!r}; "
                "use another --toolchain label for a different preparation"
            )
    if not tree.exists():
        git(job["worktree"], "worktree", "add", "--detach", str(tree), job["rev"])
        record.unlink(missing_ok=True)
    for rel in job["links"]:
        src, dst = Path(job["worktree"]) / rel, tree / rel
        if not dst.exists() and not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
    return tree


def next_ready(jobs: list[dict]) -> dict | None:
    by_id = {j["id"]: j for j in jobs}
    ready = []
    for j in jobs:
        if j["state"] != "queued":
            continue
        deps = [by_id.get(d, {"state": "missing"})["state"] for d in j["after"]]
        bad = [d for d, s in zip(j["after"], deps) if s not in ("passed", "queued", "running")]
        if bad:
            update_job(j["id"], state="blocked", finished=now(), reason=f"prerequisite not passed: {', '.join(bad)}")
            continue
        if all(s == "passed" for s in deps):
            ready.append(j)
    ready.sort(key=lambda j: (RELEASES[j["release"]], j["id"]))
    return ready[0] if ready else None


class Dispatcher:
    def __init__(self):
        self.child = None
        self.job_id = None

    def stop(self, signum, _frame):
        if self.child and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
        if self.job_id:
            left = reap(self.job_id)
            update_job(self.job_id, state="interrupted", finished=now(), survivors=left)
        PAUSED.unlink(missing_ok=True)
        sys.exit(128 + signum)

    def run_job(self, job: dict) -> bool:
        """Returns False when a lock was busy and the job stays queued."""
        out = RESULTS / job["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "started").unlink(missing_ok=True)
        try:
            tree = resolve_tree(job)
        except Exception as exc:  # noqa: BLE001 - recorded as the job's failure
            update_job(job["id"], state="failed", finished=now(), reason=f"tree: {exc}")
            print(f"{now()} {job['id']} failed: tree: {exc}", flush=True)
            return True
        locks = ["flock", "-n", "-E", str(BUSY), "-x", str(VERIFY_LOCK)]
        if job["kind"] == "timed":
            locks += ["flock", "-n", "-E", str(BUSY), "-x", str(BUILD_LOCK)]
        self.job_id = job["id"]
        self.child = subprocess.Popen(
            [*locks, sys.executable, "-I", str(SELF), "_exec", job["id"], str(tree)],
            start_new_session=True, stdin=subprocess.DEVNULL,
        )
        timeout = job["timeout_min"] * 60
        try:
            rc = self.child.wait(timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                rc = self.child.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                rc = self.child.wait()
            timed_out = True
        left = reap(job["id"])
        self.child, self.job_id = None, None
        if rc == BUSY and not (out / "started").exists():
            return False
        result = out / "result.json"
        fields = json.loads(result.read_text()) if result.exists() else {}
        state = fields.get("state", "interrupted")
        if timed_out:
            state, fields["reason"] = "failed", f"timeout after {job['timeout_min']} min"
        if left:
            state, fields["reason"] = "failed", "left background processes; they were killed"
            fields["survivors"] = left
        if fields.get("reason") == "command modified tracked files" and not job["in_place"]:
            # Discard the dirtied snapshot; the next job on this key gets a fresh one.
            git(job["worktree"], "worktree", "remove", "--force", str(tree), check=False)
            (TREES / f"{tree.name}.json").unlink(missing_ok=True)
        update_job(job["id"], state=state, finished=now(), rc=rc, **{k: v for k, v in fields.items() if k != "state"})
        print(f"{now()} {job['id']} {state} rc={rc} {job['title']}", flush=True)
        return True


def cmd_run(a) -> None:
    setup_state()
    lock_fd = os.open(STATE / "dispatcher.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("ember-queue: another dispatcher is running")
    orphans = survivors("")
    if orphans:
        print("ember-queue: queued-job processes survive from an earlier run:", file=sys.stderr)
        for pid, cmd in orphans:
            print(f"  {pid} {cmd}", file=sys.stderr)
        sys.exit("ember-queue: inspect and stop them before dispatching")
    for j in all_jobs():
        if j["state"] == "running":
            update_job(j["id"], state="interrupted", finished=now(), reason="dispatcher stopped mid-run")
    d = Dispatcher()
    signal.signal(signal.SIGTERM, d.stop)
    signal.signal(signal.SIGINT, d.stop)
    print(f"{now()} dispatcher pid {os.getpid()} on {STATE}", flush=True)
    while True:
        job = next_ready(all_jobs())
        if job is None:
            PAUSED.unlink(missing_ok=True)
            if not a.loop:
                return
            time.sleep(15)
            continue
        if job["kind"] == "timed":
            PAUSED.touch()  # stop admitting new builds while timing is next
        else:
            PAUSED.unlink(missing_ok=True)
        update_job(job["id"], state="running", started=now())
        if not d.run_job(job):
            update_job(job["id"], state="queued")
            print(f"{now()} {job['id']} lock busy; requeued", flush=True)
            time.sleep(30)
        elif job["kind"] == "timed":
            PAUSED.unlink(missing_ok=True)
        if a.once:
            return


# ---------------------------------------------------------------- exec


def probe_gpu() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return {"gpu": out.stdout.strip() or out.stderr.strip(), "compute_apps": apps.stdout.strip()}


def probe_tree(tree: Path) -> dict:
    info = {}
    mojo = tree / ".venv/bin/mojo"
    if mojo.exists():
        real = mojo.resolve()
        info["mojo"] = {"path": str(real), "sha256": sha256(real)}
    wheels = sorted((tree / "dist").glob("*.whl"), key=lambda p: p.stat().st_mtime)
    if wheels:
        info["wheel"] = {"path": str(wheels[-1]), "sha256": sha256(wheels[-1])}
    return info


def scan_log(log: Path) -> dict:
    text = log.read_text(errors="replace").splitlines()
    pick = lambda pat: [l for l in text if re.search(pat, l)][-20:]  # noqa: E731
    return {
        "skip_lines": pick(r"(?i)\bskip(ped)?\b"),
        "import_lines": pick(r"ember/(__init__\.py|_ext)"),
        "spark_lines": pick(r"(?i)spark.*\b(run|id)\b"),
        "summary_lines": pick(r"(?i)(\d+ (passed|failed|error)|^(OK|FAILED)\b|tests? (passed|failed))"),
    }


def cmd_exec(a) -> None:
    """Runs inside the locks. Records what ran, then the command's outcome."""
    job = load_job(a.id)
    tree = Path(a.tree)
    out = RESULTS / job["id"]
    (out / "started").write_text(now())
    artifacts = out / "out"
    artifacts.mkdir(exist_ok=True)
    meta = {"job": job, "tree": str(tree), "host": os.uname().nodename, "start": now()}
    state, reason = "passed", ""
    log = out / "log.txt"
    with open(log, "w") as f:
        f.write(f"# {job['id']} {job['title']}\n# tree {tree}\n# {job['command']}\n")
        f.flush()
        record = TREES / f"{tree.name}.json"
        env = {
            k: v for k, v in os.environ.items()
            if k not in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "EMBER_OPTIM_TEST")
            and not k.startswith("EMBER_REQUIRE_")
        }
        # Skip gate (test/run.py, test/python/conftest.py): visible jobs must
        # run their GPU cases, and every job needs torch unless --env opts out.
        env["EMBER_REQUIRE_TORCH"] = "1"
        env.update(job["env"])
        env.update(
            EMBER_REQUIRE_GPU="1" if job["gpu"] == "visible" else "0",
            EMBER_QUEUE_JOB=job["id"],
            EMBER_QUEUE_RESULTS=str(artifacts),
            MODULAR_CACHE_DIR=str(CACHE / job["toolchain"] / job["rev"][:12]),
            MAKEFLAGS="-j1",
        )
        if job["gpu"] == "masked":
            env["CUDA_VISIBLE_DEVICES"] = ""
        Path(env["MODULAR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

        def sh(command: str) -> int:
            proc = subprocess.Popen(
                ["bash", "-o", "pipefail", "-c", command], cwd=tree, env=env,
                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
            return proc.wait()

        if job["prepare"] and not job["in_place"] and not record.exists():
            f.write(f"# prepare: {job['prepare']}\n")
            f.flush()
            if sh(job["prepare"]):
                state, reason = "failed", "prepare failed"
            else:
                write_json(record, {"prepare": job["prepare"], "diff": tracked_state(tree)[1], "at": now()})
        if state == "passed" and not job["in_place"] and not record.exists():
            write_json(record, {"prepare": None, "diff": "", "at": now()})
        expected = "" if job["in_place"] else json.loads(record.read_text())["diff"] if record.exists() else None
        head, diff = tracked_state(tree)
        meta["inputs"] = {"head": head, "tracked_diff": diff}
        if state == "passed" and (head != job["rev"] or diff != expected):
            state, reason = "failed", "inputs changed: tree is not at the frozen revision and preparation"
        meta["gpu_before"] = probe_gpu()
        if state == "passed":
            f.write(f"# start {now()} gpu={job['gpu']} MODULAR_CACHE_DIR={env['MODULAR_CACHE_DIR']}\n")
            f.flush()
            rc = sh(job["command"])
            meta["command_rc"] = rc
            if rc:
                state, reason = "failed", f"command exited {rc}"
            if tracked_state(tree) != (head, diff):
                state, reason = "failed", "command modified tracked files"
        f.write(f"# end {now()} {state} {reason}\n")
    meta.update(end=now(), gpu_after=probe_gpu(), tree_probe=probe_tree(tree), log_scan=scan_log(log))
    write_json(out / "meta.json", meta)
    write_json(out / "result.json", {"state": state, "reason": reason})
    sys.exit(0 if state == "passed" else 1)


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(prog="ember-queue", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit", help="queue a verification job")
    s.add_argument("--by", required=True, help="submitting thread or owner, such as Port")
    s.add_argument("--title", required=True)
    s.add_argument("--worktree", required=True)
    s.add_argument("--rev", required=True, help="committed revision; the job runs exactly this")
    s.add_argument("--toolchain", required=True, help="label such as stock-1.2.0 or stock-1.3.0")
    s.add_argument("--kind", choices=["check", "timed"], default="check")
    s.add_argument("--gpu", choices=["masked", "visible"], default="masked")
    s.add_argument("--release", default="alpha", help="alpha, sdk, stable or other")
    s.add_argument("--after", action="append", default=[], help="job that must pass first")
    s.add_argument("--prepare", help="one-time command that adapts a new snapshot, such as switching pins")
    s.add_argument("--in-place", action="store_true", help="run in the worktree itself; it must stay clean")
    s.add_argument("--link", action="append", default=[], help="untracked path to symlink into the snapshot, such as data")
    s.add_argument("--env", action="append", default=[], help="K=V for the command")
    s.add_argument("--timeout", type=int, default=120, help="minutes")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_submit)

    s = sub.add_parser("status", help="show the queue or one job")
    s.add_argument("id", nargs="?")
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("log", help="tail a job's log")
    s.add_argument("id")
    s.add_argument("-n", type=int, default=60)
    s.set_defaults(fn=cmd_log)

    s = sub.add_parser("cancel", help="drop a queued job")
    s.add_argument("id")
    s.set_defaults(fn=cmd_cancel)

    s = sub.add_parser("build", help="compile-only work under the shared build lock")
    s.add_argument("--worktree", default=".")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_build)

    s = sub.add_parser("run", help="dispatch queued jobs (Integration only)")
    s.add_argument("--loop", action="store_true", help="keep dispatching until stopped")
    s.add_argument("--once", action="store_true", help="dispatch at most one job")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("_exec")
    s.add_argument("id")
    s.add_argument("tree")
    s.set_defaults(fn=cmd_exec)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
