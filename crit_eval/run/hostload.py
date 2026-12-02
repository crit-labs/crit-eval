"""CPU time other processes take during a measurement.

Engines that compute on the host (CPU expert paths, host-side samplers) slow down when other programs run, and a
speed case can then fail the disturbed or lower_context checks without anything wrong in the engine. HostLoad
reports how many CPU cores the rest of the machine kept busy over an interval: the host's busy CPU time minus this
process's own, over the wall time. None where the host gives no total (other platforms) or on any read error.

An engine that computes on the host (computes_on_host) is measured on a quiet host (protocol speed.host_quiet): a
case during which other processes held more than max_other_cores is measured once more after the host quiets
(wait_for_quiet, bounded), and a case still contended then fails the host_quiet gate. The numbers are never adjusted.
"""
import os
import time


def _host_busy_seconds():
    """Busy CPU seconds of the whole host since boot, or None."""
    try:
        if os.name == "nt":
            import ctypes
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None
            # kernel time includes idle time; units of 100 ns
            return (kernel.value - idle.value + user.value) / 1e7
        with open("/proc/stat", encoding="ascii") as f:
            fields = f.readline().split()
        if fields[0] != "cpu":
            return None
        values = [int(v) for v in fields[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)   # idle + iowait
        busy = sum(values[:8]) - idle                               # user..steal, guests already counted in user
        return busy / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _own_seconds():
    t = os.times()
    return t.user + t.system


class HostLoad:
    """start(), then cores() after the interval: average CPU cores other processes used, or None."""

    def start(self):
        self.wall, self.host, self.own = time.perf_counter(), _host_busy_seconds(), _own_seconds()
        self.replays = _replays()
        return self

    def cores(self):
        host = _host_busy_seconds()
        if host is None or self.host is None or _replays() != self.replays:
            return None   # requests a resumed round's journal answered: the host's load then is not theirs
        wall = time.perf_counter() - self.wall
        if wall <= 0:
            return None
        return max(0.0, (host - self.host) - (_own_seconds() - self.own)) / wall


def _replays():
    from .journal import active
    written = active()
    return written.replays if written is not None else 0


def computes_on_host(info):
    """Whether an engine computes on the host CPU: its facts' host_bytes_per_pass declares bytes the CPU computes
    (`cpu`: a CPU expert tier)."""
    found = (info or {}).get("host_bytes_per_pass")
    return isinstance(found, dict) and bool(found.get("cpu"))


def contended(info, other, rule):
    """Whether a case measured with `other` CPU cores held by other processes needs a quiet host (protocol
    speed.host_quiet): an engine that computes on the host, and more than max_other_cores."""
    return bool(rule) and computes_on_host(info) and other is not None and other > float(rule["max_other_cores"])


def wait_for_quiet(rule, sleep=None):
    """Wait up to the rule's wait_seconds for other processes to hold at most max_other_cores, read over windows of
    window_seconds. Returns {waited_s, other_cpu_cores (the last window's), quiet}."""
    limit, bound, window = float(rule["max_other_cores"]), float(rule["wait_seconds"]), float(rule["window_seconds"])
    waited = 0.0
    while True:
        load = HostLoad().start()
        (sleep or time.sleep)(window)
        cores, waited = load.cores(), waited + window
        if cores is None or cores <= limit or waited >= bound:
            return {"waited_s": round(waited, 1), "other_cpu_cores": None if cores is None else round(cores, 2),
                    "quiet": cores is None or cores <= limit}
