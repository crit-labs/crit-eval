"""crit eval: one benchmark and quality suite that every engine runs the same way."""
import json
import os
import re
from pathlib import Path

try:
    from crit_core import registry as _registry
except ImportError:   # a crit-core before its registry holds these architectures' rules and templates itself
    _registry = None
if _registry is not None:
    # crit-core holds no model family's rules or templates: those of the architectures the reference reads come from
    # here, imported when it first derives a lone GGUF's config.json or looks for a model's missing chat template
    # (installed, the entry points name them too).
    _registry.register("gguf_config", "crit_eval.architectures.gguf_config:CONFIG_RULES")
    _registry.register("chat_templates", "crit_eval.architectures:CHAT_TEMPLATES")

# The package holds its suite, protocol, probes and examples; a checkout of crit-eval is its parent.
EVAL_DIR = Path(__file__).resolve().parent
SUITE_DIR = EVAL_DIR / "suite"
__version__ = "0.10.3"
CONTRACT = "eval-v1"
PROTOCOL_ID = re.compile(r"crit-eval-v(\d+)\.(\d+)\.(\d+)")
# The ids before crit-eval had its own repository (crit-eval-v4, crit-eval-v4.1, ... crit-eval-v8): major and minor.
EARLIER_ID = re.compile(r"crit-eval-v([1-9]\d*)(?:\.(\d+))?")


def protocol_version(identifier):
    """crit-eval-v0.1.0 -> (0, 1, 0). An earlier id sorts below every such version: crit-eval-v4.1 -> (-1, 4, 1)."""
    text = str(identifier)
    match = PROTOCOL_ID.fullmatch(text)
    if match:
        return tuple(int(part) for part in match.groups())
    match = EARLIER_ID.fullmatch(text)
    if match:
        return -1, int(match[1]), int(match[2] or 0)
    raise ValueError(f"not a crit-eval protocol id: {identifier}")


def prefill_cases(protocol, unmeasurable=None):
    """The protocol's prefill cases a run scores prefill over: its speed.prefill_cases but those the prepared data
    records as not measurable for the model (unmeasurable: {case id: why}, prepare's speed_unmeasurable)."""
    skip = unmeasurable or {}
    return [case for case in protocol["speed"].get("prefill_cases", []) if case not in skip]


def protocol_series(identifier):
    """What two protocols share when their scores compare and data prepared under one runs under the other: the minor
    version before 1.0 (crit-eval-v0.1.x), the major from 1.0 on; an earlier id's major (docs/README.md)."""
    major, minor, _ = protocol_version(identifier)
    return (major, minor) if major <= 0 else (major,)


# The context a user wants engines built for, unless settings.toml's context_tokens says otherwise; the model's
# positions and the device's memory may allow less.
DEFAULT_CONTEXT_TOKENS = 200_000
# The device memory an engine leaves free at its peak, unless settings.toml's vram_headroom_gib says otherwise: what
# keeps a desktop's own use of the device from pushing the engine's memory into host memory. It is the user's
# knob: every GiB of it is a GiB the engine's weights, KV cache or expert cache do not get. The default is crit Core's
# (crit_plugins.memory.HEADROOM, which its loader leaves free).
from crit_plugins.memory import HEADROOM as _HEADROOM   # noqa: E402 - Core's, in every crit-core it takes
VRAM_HEADROOM_GIB = _HEADROOM / (1 << 30)
# The host memory a run leaves available, unless settings.toml's ram_headroom_gib says otherwise: crit Core's default
# too (crit_plugins.memory.HOST_HEADROOM, which crit run and the engine's spec take).
from crit_plugins.memory import HOST_HEADROOM as _HOST_HEADROOM   # noqa: E402 - Core's
RAM_HEADROOM_GIB = _HOST_HEADROOM / (1 << 30)
# The crit project whose settings.toml holds the machine's settings, when crit names it: crit run and crit eval set it to
# the project they use (crit run's --project; crit's checkout, or for a crit installed without one the folder it runs
# in), so an installed crit's Eval reads the same settings as its runs.
PROJECT_VARIABLE = "CRIT_PROJECT"


def checkouts():
    """The checkouts crit-eval runs from: crit-eval's (when the package is not installed into site-packages) and the
    crit
    checkout of the crit_core it imports, which holds the machine's settings.toml."""
    import crit_core
    found = [EVAL_DIR.parent, Path(crit_core.__file__).resolve().parents[3]]
    return [root for i, root in enumerate(found) if root not in found[:i] and (root / ".git").exists()]


def machine_settings():
    """Memory thresholds from settings.toml (vram_headroom_gib, ram_headroom_gib, context_reserve_gib), the wanted context
    (context_tokens), the reference package source (eval_packages, crit_eval.quality.packages) and whether the
    reference may run a checkpoint's own modeling code (trust_remote_code, crit_eval.quality.checkpoints): the crit project's
    that crit names (PROJECT_VARIABLE), else crit-eval's checkout's, else the crit checkout's (checkouts); without one
    crit-eval uses the protocol's defaults, VRAM_HEADROOM_GIB and DEFAULT_CONTEXT_TOKENS."""
    named = os.environ.get(PROJECT_VARIABLE)
    roots = [Path(named)] if named else checkouts()
    path = next((root / "settings.toml" for root in roots if (root / "settings.toml").is_file()), None)
    if path is None:
        return {}
    import tomllib
    value = tomllib.loads(path.read_text(encoding="utf-8"))
    found = {key: float(value[key]) for key in ("vram_headroom_gib", "ram_headroom_gib", "context_reserve_gib")
             if isinstance(value.get(key), (int, float)) and not isinstance(value.get(key), bool)}
    if type(value.get("context_tokens")) is int and value["context_tokens"] > 0:
        found["context_tokens"] = value["context_tokens"]
    if isinstance(value.get("eval_packages"), str) and value["eval_packages"]:
        found["eval_packages"] = value["eval_packages"]
    if value.get("trust_remote_code") is True:
        found["trust_remote_code"] = True
    return found


def requested_context():
    """The context the user wants: settings.toml's context_tokens, else DEFAULT_CONTEXT_TOKENS."""
    return machine_settings().get("context_tokens", DEFAULT_CONTEXT_TOKENS)


def portable_path(path):
    """A path as results store it, naming no user: relative to a checkout crit-eval runs from (posix) inside it, `~/...` inside
    the home directory, the bare file name where another user directory (/home/NAME, C:/Users/NAME, WSL's
    /mnt/c/Users/NAME) holds it, else the absolute path (toolkits under /usr/local or Program Files). None stays
    None."""
    if path is None:
        return None
    path = Path(os.path.abspath(path))
    for root, prefix in [(root, "") for root in checkouts()] + [(Path.home(), "~/")]:
        try:
            return prefix + path.relative_to(root).as_posix()
        except ValueError:
            pass
    if any(part.lower() in ("users", "home") for part in path.parts[:-2]):
        return path.name
    return path.as_posix()


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1)
        handle.write("\n")
    os.replace(temporary, path)
