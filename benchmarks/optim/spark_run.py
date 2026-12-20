"""Write benchmark runs in Spark run schema v2.

This module holds the whole run format and its provenance fields, so a later
schema changes only this file. Each attempt is a fresh directory
`GROUP/LABEL-UUID4` under the runs root, and its `run_id` is that path. It
holds `metrics.jsonl` with one `run` header, `point` events and exactly one
`end` event, `gpu.jsonl` from Spark's sampler, and raw logs or traces.

An untraced measurement is imported after it finishes as its own run with
role `control`, linked by `control_for` to the run it measures.
"""

import base64
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 2
ROLES = ("experiment", "baseline", "candidate", "control")
STATUSES = ("completed", "failed", "interrupted")
INTERRUPTS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def timestamp():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


def repo_name(path):
    """`owner/repo` from the origin URL, else the checkout's directory name."""
    try:
        url = _git(path, "remote", "get-url", "origin")
    except subprocess.CalledProcessError:
        return Path(_git(path, "rev-parse", "--show-toplevel")).name
    match = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?/?$", url)
    return match.group(1) if match else url


def repo_state(path, revision="HEAD"):
    """Full commit ID and whether the work tree differs from it.

    A revision other than HEAD is read from Git objects, so it is clean.
    """
    commit = _git(path, "rev-parse", "--verify", revision + "^{commit}")
    dirty = bool(_git(path, "status", "--porcelain")) if revision == "HEAD" else False
    return {"commit": commit, "dirty": dirty}


def mojo_compiler(launcher, *, stock=False, cache_dir=None):
    """Identify the Mojo compiler behind a launcher, and its environment.

    The `mojo` command of the official wheel is a Python script that executes
    `MODULAR_MOJO_MAX_DRIVER_PATH`. Build with the returned driver and
    environment, so the hashed binary is the compiler that ran. A banner of
    plain `1.2.0` or `1.3.0` counts as official only when the binary matches
    the installed wheel's recorded digest. For explicit stock comparisons,
    ignore the calling shell's SDK selection and verify the paired MAX wheel.
    """
    launcher = Path(launcher).expanduser().absolute()
    env = dict(os.environ)
    env.pop("SPARK_TRACE", None)
    if stock:
        # _mojo_env overlays the ambient environment on top of wheel defaults.
        env = {
            k: v
            for k, v in env.items()
            if (
                k.startswith("EMBER_QUEUE_")
                or not k.startswith(("MODULAR_", "MOJO_", "EMBER_"))
            )
            and k not in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")
        }
        env["VIRTUAL_ENV"] = str(launcher.parent.parent)
        env["PATH"] = str(launcher.parent) + os.pathsep + env["PATH"]
    if cache_dir is not None:
        env["MODULAR_CACHE_DIR"] = str(cache_dir)
    packages = {}
    with launcher.open("rb") as f:
        head = f.readline(4096)
    if head.startswith(b"#!"):
        interpreter = head[2:].decode().split()
        env, packages = json.loads(
            subprocess.check_output(
                [
                    *interpreter,
                    "-I",
                    "-c",
                    "import json\nfrom mojo.run import _mojo_env\n"
                    "from importlib.metadata import distributions\n"
                    "packages = {p.name: p.version for p in distributions() "
                    "if p.name in ('mojo', 'max', 'max-core')}\n"
                    "print(json.dumps([_mojo_env(), packages]))",
                ],
                env=env,
                text=True,
            )
        )
    elif stock:
        raise ValueError(f"Expected a stock wheel's bin/mojo launcher: {launcher}")
    driver = Path(env.get("MODULAR_MOJO_MAX_DRIVER_PATH") or launcher).resolve()
    probe = {k: v for k, v in env.items() if k != "MODULAR_MOJO_MAX_DRIVER_PATH"}
    output = subprocess.check_output(
        [str(driver), "--version"], env=probe, text=True
    ).strip()
    digest = sha256(driver)
    words = output.split()
    banner = words[1] if len(words) > 1 and words[0] == "Mojo" else None
    wheel = _wheel_record(driver, digest)
    if banner and "+" in banner:
        version, verified, evidence = banner, True, "version banner names the build"
    elif banner and wheel and wheel["record"] == f"mojo_compiler {banner}":
        version, verified, evidence = (
            banner,
            True,
            "matches the digest in " + wheel["record"],
        )
    else:
        version, verified, evidence = None, False, None
    if stock:
        expected = {"1.2.0": "26.7.0", "1.3.0": "26.8.0"}.get(version)
        if (
            not expected
            or packages != {"mojo": version, "max": expected, "max-core": expected}
            or not driver.is_relative_to(launcher.parent.parent.resolve())
        ):
            raise ValueError(
                f"Unverified stock toolchain: {driver}, {output}, {packages}"
            )
    compiler = {
        "name": "mojo",
        "version": version,
        "max_version": packages.get("max"),
        "launcher": str(launcher),
        "import_path": env.get("MODULAR_MOJO_MAX_IMPORT_PATH"),
        "version_output": output,
        "binary_sha256": digest,
        "verified": verified,
        "path": str(driver),
        "evidence": evidence,
    }
    return compiler, {**env, "MODULAR_MOJO_MAX_DRIVER_PATH": str(driver)}


def _wheel_record(driver, digest):
    """The installed wheel that lists this binary with this digest, if any."""
    expected = (
        "sha256="
        + base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode()
    )
    for site in driver.parents:
        for record in site.glob("mojo_compiler-*.dist-info/RECORD"):
            relative = driver.relative_to(site).as_posix()
            for line in record.read_text().splitlines():
                path, _, rest = line.partition(",")
                if path == relative:
                    if rest.split(",")[0] != expected:
                        return None
                    name, version = record.parent.name[: -len(".dist-info")].rsplit(
                        "-", 1
                    )
                    return {"record": f"{name} {version}", "version": version}
    return None


def hardware(cuda_home):
    """Host, driver and visible GPUs, read on the machine that runs the work."""
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    gpus, drivers = [], set()
    for row in rows:
        index, gpu_uuid, name, memory, driver = (
            field.strip() for field in row.split(",")
        )
        gpus.append(
            {
                "index": int(index),
                "uuid": gpu_uuid,
                "name": name,
                "vram_mib": int(memory),
            }
        )
        drivers.add(driver)
    toolkit = Path(cuda_home) / "version.json"
    release = platform.release()
    return {
        "os": {
            "name": _os_name(),
            "kernel": release,
            "wsl": "microsoft" in release.lower(),
        },
        "driver": drivers.pop() if len(drivers) == 1 else None,
        # Mojo programs call the CUDA driver API and load no CUDA runtime.
        "cuda_runtime": None,
        "cuda_toolkit": json.loads(toolkit.read_text())["cuda"]["version"]
        if toolkit.is_file()
        else None,
        "gpus": gpus,
        "cpu": _cpu_model(),
    }


def _os_name():
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return platform.system()


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").open():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite value {value}")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


class Run:
    """A fresh attempt directory and its event log.

    `header` holds the v2 fields other than `schema` and `run_id`: `role`,
    `repos`, `framework`, `compiler`, `hardware`, `config`, `dataset`, `seed`
    and, for controls, `control_for`, `traced` and `source_sha256`. Pass
    `started` to import a finished measurement with its original time.
    """

    def __init__(self, root, group, label, header, started=None):
        if header["role"] not in ROLES:
            raise ValueError(f"Unknown role {header['role']}")
        missing = {
            "repos",
            "framework",
            "compiler",
            "hardware",
            "config",
            "dataset",
            "seed",
        } - header.keys()
        if missing:
            raise ValueError(f"Missing run fields {sorted(missing)}")
        self.id = f"{group}/{label}-{uuid.uuid4()}"
        self.folder = Path(root) / self.id
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        self.folder.mkdir()  # Never reuse a directory.
        self.started = started or datetime.now(timezone.utc)
        self.progress = {}
        self.ended = False
        self._write(
            {
                "kind": "run",
                "timestamp": _iso(self.started),
                "schema": SCHEMA,
                "run_id": self.id,
                "role": header["role"],
                **header,
            }
        )

    def _write(self, event):
        _finite(event)
        with (self.folder / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
            f.flush()

    def log(self, kind, at=None, **fields):
        if self.ended or kind in ("run", "end"):
            raise RuntimeError(f"Cannot log {kind} in {self.id}")
        self._write({"kind": kind, "timestamp": at or timestamp(), **fields})

    def end(self, status, ended=None, exit_code=None, signal_name=None, reason=None):
        """Write the single end event with the outcome and last progress."""
        if self.ended:
            raise RuntimeError(f"{self.id} already ended")
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status}")
        ended = ended or datetime.now(timezone.utc)
        event = {
            "kind": "end",
            "timestamp": _iso(ended),
            "status": status,
            "elapsed_s": (ended - self.started).total_seconds(),
            **self.progress,
        }
        for key, value in (
            ("exit_code", exit_code),
            ("signal", signal_name),
            ("reason", reason),
        ):
            if value is not None:
                event[key] = value
        self._write(event)
        self.ended = True

    def path(self, name):
        return self.folder / name

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        """End an unfinished run with the outcome of the block."""
        if not self.ended:
            if kind is None:
                self.end("completed")
            elif issubclass(kind, KeyboardInterrupt):
                self.end(
                    "interrupted",
                    signal_name="SIGINT",
                    reason="Interrupted by the user",
                )
            else:
                self.end("failed", reason=f"{kind.__name__}: {error}")
        return False


def _iso(moment):
    return moment.isoformat(timespec="microseconds").replace("+00:00", "Z")


@contextmanager
def telemetry(path, spark, interval):
    """Sample the GPU into `path` while the body runs."""
    with Path(path).open("w") as f:
        sampler = subprocess.Popen(
            [
                sys.executable,
                str(Path(spark) / "telemetry" / "sample.py"),
                "--count",
                "0",
                "--interval",
                str(interval),
            ],
            stdout=f,
        )
        try:
            yield
        finally:
            sampler.terminate()
            sampler.wait()


class Outcome:
    """A finished child process: timestamped stdout lines and how it ended."""

    def __init__(self):
        self.lines = []  # (UTC time received, line)
        self.stdout = b""
        self.started = datetime.now(timezone.utc)
        self.ended = None
        self.status = "completed"
        self.exit_code = None
        self.signal = None
        self.reason = None

    def end_fields(self):
        return dict(
            ended=self.ended,
            exit_code=self.exit_code,
            signal_name=self.signal,
            reason=self.reason,
        )


def execute(command, env=None):
    """Run a child to completion, recording each stdout line as it arrives."""
    outcome = Outcome()
    chunks = []
    stderr = tempfile.TemporaryFile()
    child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=stderr)
    try:
        for raw in child.stdout:
            chunks.append(raw)
            outcome.lines.append((timestamp(), raw.decode().rstrip("\n")))
        child.wait()
    except KeyboardInterrupt:
        child.send_signal(signal.SIGINT)
        child.wait()
        outcome.status, outcome.signal = "interrupted", "SIGINT"
        outcome.reason = "Interrupted by the user"
    stderr.seek(0)
    errors = stderr.read().decode(errors="replace")
    stderr.close()
    outcome.ended = datetime.now(timezone.utc)
    outcome.stdout = b"".join(chunks)
    code = child.returncode
    if outcome.status == "completed" and code:
        if code < 0:
            sig = signal.Signals(-code)
            outcome.signal = sig.name
            outcome.status = "interrupted" if sig in INTERRUPTS else "failed"
        else:
            outcome.exit_code = code
            outcome.status = "failed"
        ending = f"terminated by {outcome.signal}" if code < 0 else f"exit code {code}"
        outcome.reason = (errors.strip().splitlines() or [ending])[-1][:500]
    elif outcome.status == "completed":
        outcome.exit_code = 0
    return outcome


def import_control(root, group, label, target, header, outcome, files, record):
    """Import a finished untraced measurement as a control of `target`.

    `record(run)` logs the points from `outcome.lines` with their original
    times and may raise to mark the import failed. `files` maps run file
    names to staged paths, such as gpu.jsonl. Returns the control run.
    """
    header = dict(
        header,
        role="control",
        control_for=target.id,
        traced=False,
        source_sha256=hashlib.sha256(outcome.stdout).hexdigest(),
    )
    run = Run(root, group, label, header, started=outcome.started)
    run.path("timing.log").write_bytes(outcome.stdout)
    for name, staged in files.items():
        if Path(staged).exists() and Path(staged).stat().st_size:
            shutil.copyfile(staged, run.path(name))
    try:
        record(run)
    except Exception as error:
        run.end(
            "failed",
            ended=outcome.ended,
            reason=f"{type(error).__name__}: {error}",
            exit_code=outcome.exit_code,
        )
        raise
    run.end(outcome.status, **outcome.end_fields())
    return run


def read_events(folder):
    """Complete JSON lines of a run's metrics, ignoring a partial last line."""
    events = []
    for line in (
        (Path(folder) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return events


def check_dashboard(run_id, folder, url):
    """Confirm the dashboard serves every log line, or explain why not."""
    import urllib.parse
    import urllib.request

    for name in ("metrics.jsonl", "gpu.jsonl", "trace.jsonl"):
        path = Path(folder) / name
        if not path.exists():
            continue
        query = urllib.parse.urlencode({"run": run_id, "file": name})
        try:
            with urllib.request.urlopen(f"{url}/api/file?{query}", timeout=10) as r:
                served = json.load(r)
        except OSError as error:
            return f"dashboard unavailable at {url}: {error}"
        lines = len(path.read_text().splitlines())
        if served["skipped"] or len(served["events"]) != lines or not lines:
            return f"Spark serves {name} incompletely"
    return None
