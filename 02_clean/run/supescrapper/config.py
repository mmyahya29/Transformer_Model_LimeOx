"""Where supescrapper keeps its files: one data home, one config file, resolved the same way everywhere.

An installed ``supescrapper`` command has no repo to write into, so every default output path is
``home / <step-relative path>`` and ``home`` is decided once, here, in this order:

1. ``--data-home PATH`` — this run only.
2. ``SUPESCRAP_HOME`` — this shell only.
3. ``home:`` in the config file — every run, on this device.
4. The nearest supescrapper **checkout** walking up from the current directory (a folder holding both
   ``1_scraping/`` and ``pyproject.toml``), so a repo run still writes the documented chain files
   beside the stage folders that read them.
5. The per-user data directory (``%LOCALAPPDATA%\\supescrapper``,
   ``~/Library/Application Support/supescrapper`` or ``$XDG_DATA_HOME/supescrapper``).

The home always carries the checkout's layout — ``1_scraping/{sources,ledgers,exports,logs}``,
``2_preprocessing/exports``, ``3_validation/outputs/run``, ``4_labeling/{exports,ledgers,logs}`` — so one
relative name means the same file at home or in a repo, and a config file can re-point any prefix:

.. code-block:: yaml

    home: "D:/news-data"
    dirs:
      "1_scraping/exports": "exports/live"   # relative to home
      "1_scraping/ledgers": "E:/fast-ledgers"  # absolute wins
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CONFIG_NAME = "supescrapper.config.yaml"
HOME_ENV = "SUPESCRAP_HOME"
CONFIG_ENV = "SUPESCRAP_CONFIG"

# The layout every stage's default path is written against. Relative so a checkout and a home dir
# resolve the same names; `dirs:` in the config file re-points a prefix without changing these.
LAYOUT = (
    "1_scraping/sources",
    "1_scraping/ledgers",
    "1_scraping/logs",
    "1_scraping/exports",
    "1_scraping/residual",
    "2_preprocessing/exports",
    "2_preprocessing/checkpoints",
    "3_validation/outputs/run",
    "3_validation/checkpoints",
    "3_validation/executed",
    "3_validation/samples",
    "3_validation/logs",
    "4_labeling/exports",
    "4_labeling/ledgers",
    "4_labeling/logs",
    "4_labeling/checkpoints",
)

# Bumped by set_home() so a parsed --data-home replaces what import-time resolution cached.
_epoch = 0
_override: Path | None = None
_cache: dict[int, tuple[Path, str, str]] = {}


def _user_base(kind: str) -> Path:
    """The per-user config or data directory, per platform, without adding a dependency."""
    if os.name == "nt":
        env = "APPDATA" if kind == "config" else "LOCALAPPDATA"
        base = os.environ.get(env)
        return Path(base) if base else Path.home() / ("AppData\\Roaming" if kind == "config"
                                                      else "AppData\\Local")
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    env = os.environ.get("XDG_CONFIG_HOME" if kind == "config" else "XDG_DATA_HOME")
    if env:
        return Path(env)
    return Path.home() / (".config" if kind == "config" else ".local/share")


class ConfigError(ValueError):
    """The config file exists but cannot be honoured."""


def config_path() -> Path:
    """The config file's location: $SUPESCRAP_CONFIG, else the per-user config directory."""
    pinned = os.environ.get(CONFIG_ENV, "").strip()
    if pinned:
        return Path(pinned).expanduser()
    return _user_base("config") / "supescrapper" / CONFIG_NAME


def load() -> dict:
    """The config file's contents, or ``{}`` when there is no file.

    Read on every resolution rather than cached, so an edit takes effect on the next command.
    """
    path = config_path()
    if not path.is_file():
        return {}
    data = _parse(path)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must hold a mapping of keys, not a {type(data).__name__}")
    return data


def _parse(path: Path) -> object:
    """Read the config file as YAML, naming the file in every way it can fail.

    A malformed config is user-edited text, so a raw PyYAML traceback is the wrong answer — and the
    template this module writes is one uncommented character away from being malformed, because YAML
    double quotes process backslash escapes and a Windows path is all backslashes.
    """
    try:
        import yaml
    except ImportError as exc:  # declared in pyproject's dependencies; a bare install can still lack it
        raise ConfigError(
            f"reading {path} needs PyYAML — install it with: pip install PyYAML"
        ) from exc

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not UTF-8 text ({exc.reason}) — re-save it as UTF-8") from exc
    except OSError as exc:
        raise ConfigError(f"{path} cannot be read: {exc.strerror or exc}") from exc
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        mark = getattr(exc, "problem_mark", None)
        where = f" on line {mark.line + 1}" if mark is not None else ""
        raise ConfigError(f"{path} is not valid YAML: {problem}{where}") from exc


def _looks_like_checkout(candidate: Path) -> bool:
    """A checkout holds the step-1 folder *and* the package's own `pyproject.toml`.

    Both are required because `1_scraping` alone is what a data home grows once a run has written into
    it, and that must not be mistaken for a repo.
    """
    return (candidate / "1_scraping").is_dir() and (candidate / "pyproject.toml").is_file()


def cwd_checkout(start: Path | None = None) -> Path | None:
    """A checkout the caller is *standing in* — the walk up from `start` (cwd by default), nothing else.

    This is the arm `default()` asks about: a relative default only means what the docs say it means
    while the process is inside that folder, because Python resolves a bare `1_scraping/exports/x.csv`
    against the cwd, not against the home.
    """
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if _looks_like_checkout(candidate):
            return candidate
    return None


def find_checkout() -> Path | None:
    """The supescrapper checkout whose step scripts and notebooks this process can run, else None.

    Walks up from the cwd first, then up from this module's own file — the second arm is what a
    `pip install -e .` (or a wheel installed into the repo's own `.venv`) resolves to, so an editable
    install launched from an unrelated directory still finds the repo it points at. A wheel installed
    into a plain environment finds nothing, because `site-packages` holds neither folder.
    """
    here = cwd_checkout()
    if here is not None:
        return here
    for candidate in Path(__file__).resolve().parents:
        if _looks_like_checkout(candidate):
            return candidate
    return None


def _directory(value: object, label: str) -> str:
    """A config value that must name a directory: absent is empty, anything but a string is a mistake to name.

    Both callers need this because `str()` on a YAML list is silent: `dirs: {"1_scraping/exports": [1, 2]}`
    became the path `…\\home[1, 2]` and exited 0, so a run would have written there and called it success.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConfigError(
            f"{config_path()}: {label} must be a quoted directory path, not "
            f"{type(value).__name__} ({value!r})"
        )
    return value.strip()


def _resolve() -> tuple[Path, str, str]:
    """The data home, the sentence naming which rule chose it, and that rule's short name."""
    if _override is not None:
        return _override, "the --data-home flag", "flag"
    env = os.environ.get(HOME_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve(), f"the {HOME_ENV} environment variable", "env"
    cfg = load()
    home = _directory(cfg.get("home"), "`home:`")
    if home:
        p = Path(home).expanduser()
        if not p.is_absolute():
            # `dirs:` values may be relative because they are read against `home`; `home` itself cannot
            # be, because the directory it names would then depend on the cwd of the run — the one thing
            # this module exists to remove. Refusing beats resolving it into a silently-scattered home.
            raise ConfigError(
                f"{config_path()}: `home: {home}` is relative, so every run would write into whatever "
                f"directory it was started from. Name it absolutely "
                f"(for example {(Path.cwd() / p).resolve()}), or leave it commented."
            )
        return p, f"home: in {config_path()}", "config"
    checkout = find_checkout()
    if checkout is not None:
        return checkout, f"the supescrapper checkout at {checkout}", "checkout"
    return (_user_base("data") / "supescrapper"), "the per-user data directory", "user"


def home() -> Path:
    """The directory every default output path is written against."""
    return _all()[0]


def _all() -> tuple[Path, str, str]:
    if _epoch not in _cache:
        _cache.clear()
        _cache[_epoch] = _resolve()
    return _cache[_epoch]


def resolve() -> tuple[Path, str]:
    """`(home, why)` — `why` is what `--paths` prints, so a location is never a guess."""
    chosen, reason, _ = _all()
    return chosen, reason


def why() -> str:
    return _all()[1]


def source() -> str:
    """`'flag'`, `'env'`, `'config'`, `'checkout'` or `'user'` — which rule chose the home."""
    return _all()[2]


def set_home(path: str | Path | None) -> None:
    """Pin the home for this process (the `--data-home` arm); None clears the pin."""
    global _epoch, _override, _cache
    _override = Path(path).expanduser().resolve() if path else None
    _epoch += 1
    _cache = {}


def dirs() -> dict:
    """The `dirs:` prefix map from the config file, keys and values both strings."""
    raw = load().get("dirs") or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path()}: `dirs:` must be a mapping of path prefixes")
    return {
        str(k).replace("\\", "/").rstrip("/"): _directory(v, f"the `dirs:` value for {k!r}")
        for k, v in raw.items()
    }


def relocate(rel: str) -> str:
    """Apply the `dirs:` prefix map to one relative path, longest prefix first."""
    clean = str(rel).replace("\\", "/")
    for prefix, target in sorted(dirs().items(), key=lambda kv: -len(kv[0])):
        if clean == prefix or clean.startswith(prefix + "/"):
            rest = clean[len(prefix):].lstrip("/")
            p = Path(target).expanduser()
            return str(p / rest) if rest else str(p)
    return clean


def path_in(rel: str) -> Path:
    """An absolute Path for one relative name, honouring `dirs:` — used where a directory is needed."""
    moved = relocate(rel)
    p = Path(moved)
    return p if p.is_absolute() else home() / p


def ensure_dir(rel: str) -> Path:
    """`path_in(rel)` and create it (parents included)."""
    p = path_in(rel)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_layout() -> list[Path]:
    """Create every directory in LAYOUT under the home; returns the ones that were created."""
    made = []
    for rel in LAYOUT:
        p = path_in(rel)
        if not p.is_dir():
            p.mkdir(parents=True, exist_ok=True)
            made.append(p)
    return made


def default(rel: str) -> str:
    """The string a CLI flag should default to for the relative name `rel`.

    Standing at the root of a checkout that *is* the chosen home, it returns `rel` unchanged — which is
    what every documented command and every TUI preview already prints, and is safe because Python
    resolves a bare `1_scraping/exports/x.csv` against the cwd. Anywhere else it returns an absolute
    path under the home, because the alternative — creating `./1_scraping/` in whatever directory the
    user happened to be standing in, or writing there while `home:` names a different disk — is the bug
    this module exists to remove.
    """
    moved = relocate(rel)
    if Path(moved).is_absolute():
        return str(path_in(rel))
    if source() == "checkout" and Path.cwd().resolve() == home():
        return moved
    return str(path_in(rel))


def template() -> str:
    """The file `--init-config` writes: every key commented out, so a fresh config changes nothing.

    `reason` names the rule that chose `chosen` *right now*, and the sentence must not also recite that
    rule's own description — a checkout-less install got "chooses the per-user data directory — a
    supescrapper checkout when there is one to find, otherwise the per-user data directory".

    The suggested `home:` value is single-quoted on purpose. Double quotes make YAML interpret backslash
    escapes, so a Windows user deleting the one `#` from `home: "C:\\Labs\\supescrapper"` got
    `found unknown escape character 's'` — the file this very command writes became a config error.
    """
    chosen, reason = resolve()
    return f"""\
# supescrapper config — {config_path()}
#
# `home` is the directory every default output lands in: the scraped/preprocessed/validated/labeled
# pairs, the SQLite ledgers, the transcripts. Uncomment it and every run on this device writes there.
# Left commented, the home stays what it resolved to for this run — {reason}, at {chosen}.
# Precedence: --data-home > {HOME_ENV} > this file > checkout > per-user directory.
#
# home: '{chosen}'

# `dirs` re-points one path prefix without moving the whole home. A relative value is read against
# `home`; an absolute value is used as written. The keys are the checkout's own folder names, so a
# stage's defaults keep working either way.
#
# dirs:
#   "1_scraping/exports": "exports/live"
#   "1_scraping/ledgers": "E:/fast-ledgers"
"""


def write_config() -> tuple[Path, bool]:
    """Write the template. Returns `(path, written)` — written is False when a file was already there.

    An existing file is never overwritten: it is the one place a user may have already pinned a home,
    and `--paths` shows them what is live right now.
    """
    path = config_path()
    if path.is_file():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template(), encoding="utf-8")
    return path, True


def describe() -> list[tuple[str, str]]:
    """Everything `--paths` answers: where the home is and why, the config file, and the four steps."""
    chosen, reason = resolve()
    rows = [
        ("data home", str(chosen)),
        ("chosen by", reason),
        ("config file", str(config_path()) + ("" if config_path().is_file() else "  (absent)")),
    ]
    for rel in ("1_scraping/sources", "1_scraping/exports", "1_scraping/ledgers", "1_scraping/logs",
                "2_preprocessing/exports", "3_validation/outputs/run", "4_labeling/exports",
                "4_labeling/ledgers"):
        p = path_in(rel)
        rows.append((rel, f"{p}  ({'exists' if p.is_dir() else 'not created yet'})"))
    return rows
