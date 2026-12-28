"""The clock a run is timed with, and whether the system's own clock keeps time.

Linux steers the clock that programs read (CLOCK_MONOTONIC, Python's perf_counter) towards the time of day it is told.
Where that steering goes wrong the clock runs fast or slow for hours: under WSL2 it ran 3 to 6 % fast, so every speed
read that much too low. CLOCK_MONOTONIC_RAW is the same counter without the steering. Eval reads it wherever there is
one (now()), so its times are right either way.

Watch says so in the result: how fast the system's clock ran against the one Eval used, and, in a virtual machine that
shows its host's clock (Hyper-V and WSL2: /dev/ptp_hyperv, KVM: /dev/ptp_kvm, readable by root), how fast Eval's ran
against that. Nothing is adjusted: no clock is set, and a figure is the clock's own.
"""
import os
import time

RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)
LIMIT = 0.001          # the share two clocks may part by: ten times what a computer's crystal is off
LEAST_SECONDS = 1.0    # what is compared over at least: a reading takes microseconds
HOST_CLOCKS = ("/dev/ptp_hyperv", "/dev/ptp_kvm")


def now():
    """Seconds on the clock a run is timed with; only differences mean something."""
    return time.perf_counter() if RAW is None else time.clock_gettime(RAW)


def sleep_until(moment):
    """Sleep to `moment` on now(): a sleep counts the system's seconds, which may be shorter."""
    while (left := moment - now()) > 0:
        time.sleep(left)


def _host_seconds():
    """The host's clock as a virtual machine shows it, or None where there is none to read."""
    for path in HOST_CLOCKS:
        try:
            handle = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            return time.clock_gettime((~handle << 3) | 3)   # a clock device's id (FD_TO_CLOCKID)
        except (OSError, AttributeError):
            continue
        finally:
            os.close(handle)
    return None


def _readings():
    return {"run": now(), "system": time.perf_counter(), "host": _host_seconds()}


class Watch:
    """The clocks against each other from here on (report)."""

    def __init__(self):
        self.began = _readings()

    def report(self):
        """{"source": the clock Eval used, "seconds": what it was compared over, "system_rate": the system clock's
        seconds in one of Eval's, "run_rate": Eval's seconds in one of the host's, or None, "problem": what is wrong
        with either in one sentence, or None}."""
        wait = LEAST_SECONDS - (now() - self.began["run"])
        if wait > 0:
            time.sleep(wait)
        ended = _readings()
        took = {name: ended[name] - self.began[name] for name in ended
                if ended[name] is not None and self.began[name] is not None}
        system = took["system"] / took["run"]
        run = took["run"] / took["host"] if took.get("host", 0) > 0 else None
        return {"source": "perf_counter" if RAW is None else "monotonic_raw", "seconds": round(took["run"], 1),
                "system_rate": round(system, 5), "run_rate": None if run is None else round(run, 5),
                "problem": _problem(system, run)}


def _problem(system, run):
    if run is not None and abs(run - 1) > LIMIT:
        return (f"the clock Eval times with runs {_off(run)} by the host's clock, so every time is "
                f"{'long' if run > 1 else 'short'} and every speed {'low' if run > 1 else 'high'} by that much: "
                "measure again once the machine keeps time")
    if abs(system - 1) > LIMIT:
        return (f"the system's clock runs {_off(system)}. Eval's times are right, as it reads the unsteered clock; "
                "what programs that read the system's clock measured is off by that much, a server's own figures too "
                "where it reads that clock")
    return None


def _off(rate):
    return f"{abs(rate - 1):.1%} {'fast' if rate > 1 else 'slow'}"
