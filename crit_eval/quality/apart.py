"""The reference scored in a process of its own (score), so that the process that measures an engine never opens the
GPU: a CUDA context alone holds hundreds of MiB there until its process ends, whatever torch's allocator hands back,
and an engine sized to fill the card ran out of memory beside it.

The child (this module as __main__) prints one JSON object a line: {"log": line}, then {"result": how} or
{"refused": message, "kind": "exit" or "value"}; anything else it prints or raises reaches the user as it is."""
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from .. import EVAL_DIR

POLL_S = 0.5   # how often the caller's check() runs while the child scores


def score(model, data, log=print, check=lambda: None, **passes):
    """reference.score_here(model, data, **passes) in a child process. check() runs every POLL_S: what it raises ends
    the child."""
    import crit_core
    spec = {"model": str(model), "data": str(data), "passes": passes}
    # The child imports crit_eval and crit_core from where this process does.
    paths = [str(EVAL_DIR.parent), str(Path(crit_core.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    child = subprocess.Popen([sys.executable, "-B", "-m", __name__, json.dumps(spec)], env=env, text=True,
                             encoding="utf-8", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    lines = queue.Queue()

    def read():
        for line in child.stdout:
            lines.put(line)
        lines.put(None)
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    said = {}
    try:
        while True:
            check()
            try:
                line = lines.get(timeout=POLL_S)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                found = json.loads(line)
            except ValueError:
                found = None
            if not isinstance(found, dict):
                log(line.rstrip("\n"))
            elif "log" in found:
                log(found["log"])
            else:
                said = found
        code = child.wait()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        reader.join()
        child.stdout.close()
    if "result" in said:
        return said["result"]
    if "refused" in said:
        raise (SystemExit if said["kind"] == "exit" else ValueError)(said["refused"])
    raise RuntimeError(f"the process that scores the reference ended with code {code} and no result")


def _child(spec):
    from .reference import score_here

    def say(**found):
        print(json.dumps(found), flush=True)
    try:
        how = score_here(spec["model"], spec["data"], lambda line: say(log=str(line)), **spec["passes"])
    except SystemExit as refusal:
        return say(refused=str(refusal), kind="exit")
    except ValueError as refusal:
        return say(refused=str(refusal), kind="value")
    say(result=how)


if __name__ == "__main__":
    _child(json.loads(sys.argv[1]))
