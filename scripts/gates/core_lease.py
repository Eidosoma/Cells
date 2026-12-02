"""Coordinated non-blocking CPU pool lease for nightly tiers and weekly tier 3.

Host only: stdlib + fcntl.flock + lane_busy.py (no cells or JAX imports). Lets a background run
that already holds its primary lane lock optionally borrow additional idle CPU pools (for example
the other gate lane, or the visualizer CPUs 12-15, 28-31) when all three conditions hold:

  1. The pool's lock is acquired non-blockingly (LOCK_EX | LOCK_NB): a queued or active gate is
     never blocked or waited on.
  2. The process's allowed CPUAffinity/cpuset permits every CPU of the pool (so systemd unit
     CPUAffinity constraints are respected automatically).
  3. lane_busy.py confirms no active cells-* unit is computing on the pool's span without the lock
     (fail-closed when systemd/cgroups are unavailable).

Leased file descriptors stay open only in this wrapper process and are always unlocked and closed
on exit (and by the OS kernel even on SIGKILL). Passing no --pool arguments, or when every extra
pool is busy/locked/disallowed, falls back cleanly to --base-cpus alone.

Usage:
  python3 -I core_lease.py run --base-cpus 0,1,2,3,16,17,18,19 \
      --pool laneB:/path/laneB.lock:8,9,10,11,24,25,26,27 \
      --pool viz:/path/viz.lock:12-15,28-31 \
      [--window 5] [--threshold 0.05] [--json OUT_JSON] \
      -- CMD [ARGS...]  (any "{CPUS}" arg is replaced with the effective comma-separated CPU list)
"""

import argparse
import errno
import fcntl
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import lane_busy  # noqa: E402

KIND = "cells.core_lease@1"


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_pool(spec):
    """Parse NAME:LOCK_PATH:CPUS[:SPAN] into a normalized pool dictionary."""
    parts = spec.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(f"pool must be NAME:LOCK:CPUS[:SPAN], got {spec!r}")
    name, lock, cpus_text = parts[0].strip(), parts[1].strip(), parts[2].strip()
    span_text = parts[3].strip() if len(parts) == 4 and parts[3].strip() else cpus_text
    if not name or not lock:
        raise ValueError(f"pool name and lock must be non-empty: {spec!r}")
    cpus = sorted(lane_busy.cpu_set(cpus_text))
    span = sorted(lane_busy.cpu_set(span_text))
    if not cpus or not span:
        raise ValueError(f"pool {name!r} has empty CPU set or span: {spec!r}")
    return {"name": name, "lock": Path(lock), "cpus": cpus, "span": span}


def _close_lock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


class LeaseSet:
    """Held non-blocking pool leases; releases every lock idempotently on exit."""

    def __init__(self, base_cpus, effective_cpus, leased, skipped, held_fds,
                 orig_affinity=None, set_affinity=None):
        self.base_cpus = sorted(base_cpus)
        self.effective_cpus = sorted(effective_cpus)
        self.leased = leased
        self.skipped = skipped
        self._held_fds = list(held_fds)
        self._orig_affinity = set(orig_affinity) if orig_affinity is not None else None
        self._set_affinity = set_affinity
        self.released = False

    @property
    def cpus_csv(self):
        return ",".join(str(c) for c in self.effective_cpus)

    def release(self):
        if self.released:
            return
        self.released = True
        while self._held_fds:
            _close_lock(self._held_fds.pop())
        if self._orig_affinity is not None and self._set_affinity is not None:
            try:
                self._set_affinity(self._orig_affinity)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False

    def record(self, *, acquired_utc, released_utc=None, returncode=None):
        doc = {
            "kind": KIND,
            "acquired_utc": acquired_utc,
            "base_cpus": self.base_cpus,
            "effective_cpus": self.effective_cpus,
            "leased_pools": self.leased,
            "skipped_pools": self.skipped,
        }
        if released_utc is not None:
            doc["released_utc"] = released_utc
        if returncode is not None:
            doc["returncode"] = returncode
        return doc


def acquire_leases(base_cpus, pools, *, window=5.0, threshold=0.05,
                   check_busy=None, get_affinity=None, set_affinity=None):
    """Try to acquire each candidate pool non-blockingly; never waits, fails closed."""
    check_busy = check_busy or lane_busy.check
    get_affinity = get_affinity or (lambda: set(os.sched_getaffinity(0)))
    set_affinity = set_affinity or (lambda cpus: os.sched_setaffinity(0, set(cpus)))
    base = set(base_cpus)
    effective = set(base)
    orig_affinity = get_affinity()
    leased, skipped, held_fds = [], [], []

    for pool in pools:
        name = pool["name"]
        lock_path = Path(pool["lock"])
        pool_cpus = set(pool["cpus"])
        span_cpus = set(pool["span"])
        if pool_cpus & effective:
            skipped.append({"name": name, "lock": str(lock_path),
                            "why": "CPUs overlap already-held pool"})
            continue
        fd = None
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o664)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            why = ("lock held" if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK)
                   else f"lock failed: {error}")
            skipped.append({"name": name, "lock": str(lock_path), "why": why})
            continue

        # Verify process/cgroup CPUAffinity allows every CPU in this pool before sampling.
        try:
            set_affinity(effective | pool_cpus)
            granted = get_affinity()
        except OSError:
            granted = set()
        finally:
            try:
                set_affinity(orig_affinity)
            except OSError:
                pass
        if not (pool_cpus <= granted):
            _close_lock(fd)
            skipped.append({"name": name, "lock": str(lock_path),
                            "why": "outside allowed CPUAffinity"})
            continue

        try:
            busy_doc = check_busy(span_cpus, lock_path, window=window, threshold=threshold)
        except (OSError, subprocess.CalledProcessError) as error:
            _close_lock(fd)
            skipped.append({"name": name, "lock": str(lock_path),
                            "why": f"lane_busy check unavailable: {error}"})
            continue

        if busy_doc.get("busy"):
            _close_lock(fd)
            skipped.append({"name": name, "lock": str(lock_path),
                            "why": "lane busy without lock", "busy": busy_doc["busy"]})
            continue

        held_fds.append(fd)
        effective |= pool_cpus
        leased.append({"name": name, "lock": str(lock_path),
                       "cpus": pool["cpus"], "span": pool["span"]})

    return LeaseSet(base, effective, leased, skipped, held_fds,
                    orig_affinity=orig_affinity, set_affinity=set_affinity)


def _write_json_atomic(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def run_with_lease(base_cpus, pools, cmd, *, window=5.0, threshold=0.05, json_path=None,
                   check_busy=None, get_affinity=None, set_affinity=None):
    """Acquire idle pools, run CMD with '{CPUS}' replaced and LEASED_CPUS exported, release all."""
    set_aff = set_affinity or (lambda cpus: os.sched_setaffinity(0, set(cpus)))
    acquired = utc()
    with acquire_leases(base_cpus, pools, window=window, threshold=threshold,
                        check_busy=check_busy, get_affinity=get_affinity,
                        set_affinity=set_aff) as lease:
        try:
            set_aff(set(lease.effective_cpus))
        except OSError:
            pass
        if json_path:
            _write_json_atomic(json_path, lease.record(acquired_utc=acquired))
        resolved = [lease.cpus_csv if arg == "{CPUS}" else arg for arg in cmd]
        env = dict(os.environ, LEASED_CPUS=lease.cpus_csv)
        proc = subprocess.Popen(resolved, env=env, start_new_session=True)

        def forward(signum, _frame):
            try:
                os.killpg(proc.pid, signum)
            except ProcessLookupError:
                pass

        old_term = signal.signal(signal.SIGTERM, forward)
        old_int = signal.signal(signal.SIGINT, forward)
        rc = None
        try:
            rc = proc.wait()
        finally:
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
            if json_path:
                _write_json_atomic(json_path, lease.record(
                    acquired_utc=acquired, released_utc=utc(), returncode=rc))
        return rc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-cpus", required=True, help="already-owned lane CPUs, e.g. 0,1,2,3")
    r.add_argument("--pool", action="append", default=[],
                   help="candidate extra pool as NAME:LOCK:CPUS[:SPAN] (repeatable)")
    r.add_argument("--window", type=float, default=5.0, help="lane_busy sampling window, seconds")
    r.add_argument("--threshold", type=float, default=0.05, help="lane_busy idle CPU threshold")
    r.add_argument("--json", help="write lease metadata here")
    r.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run after --")
    a = p.parse_args(argv)
    cmd = list(a.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        p.error("command is required after --")
    base = sorted(lane_busy.cpu_set(a.base_cpus))
    if not base:
        p.error("--base-cpus must name at least one CPU")
    pools = [parse_pool(spec) for spec in a.pool]
    return run_with_lease(base, pools, cmd, window=a.window, threshold=a.threshold,
                          json_path=a.json)


if __name__ == "__main__":
    sys.exit(main())
