"""Where the training and evaluation pipeline finds its cache and the NWL23 files.

It resolves exactly as crab-core's `pipeline_data` module does (the Rust tools use that):

Cache: $CRAB_CACHE, else $XDG_CACHE_HOME/crab (not on Windows), else ~/.cache/crab.

NWL23 word graph and leaves, first match wins:
1. $CRAB_KWG and $CRAB_KLV, both set;
2. $CRAB_DATA, a data folder;
3. kwg/klv or data in <cache>/pipeline.toml, a machine-local file;
4. Macondo 1.0's and MAGPIE's default data folders, as the CLI finds them;
5. <cache>/NWL23;
6. Crab's own folder of word lists, where `crab fetch NWL23` puts them: the two files
   side by side.

A data folder holds lexica/gaddag/NWL23.kwg and lexica/NWL23.klv2 (Macondo's and
MAGPIE-DATA's layout). lexica/gaddag/NWL23.klv2 is a different leave table and is
never used.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

KWG = Path("lexica/gaddag/NWL23.kwg")
KLV = Path("lexica/NWL23.klv2")
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"


def _get(env, key):
    v = env.get(key)
    return Path(v) if v else None


def _home(env):
    return (_get(env, "USERPROFILE") or _get(env, "HOME")) if WINDOWS else _get(env, "HOME")


def cache(env=None) -> Path | None:
    env = os.environ if env is None else env
    if _get(env, "CRAB_CACHE"):
        return _get(env, "CRAB_CACHE")
    if not WINDOWS and _get(env, "XDG_CACHE_HOME"):
        return _get(env, "XDG_CACHE_HOME") / "crab"
    home = _home(env)
    return home / ".cache" / "crab" if home else None


def setting(text: str, key: str) -> str | None:
    """key = "value" (or unquoted) from a pipeline.toml; # starts a comment."""
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        k, v = (part.strip() for part in line.split("=", 1))
        if k == key:
            v = v.strip('"')
            return v or None
    return None


def pipeline_setting(key: str, env=None) -> str | None:
    c = cache(env)
    try:
        return setting((c / "pipeline.toml").read_text(encoding="utf-8"), key) if c else None
    except OSError:
        return None


def _folder(d: Path):
    k, l = d / KWG, d / KLV
    return (k, l) if k.is_file() and l.is_file() else None


def _defaults(env):
    if WINDOWS:
        local = _get(env, "LOCALAPPDATA")
        return [(local / "Macondo" / "data", "Macondo data"), (local / "MAGPIE" / "data", "MAGPIE data")] if local else []
    home = _home(env)
    if not home:
        return []
    if MACOS:
        macondo = home / "Library" / "Application Support" / "Macondo" / "data"
    else:
        macondo = (_get(env, "XDG_DATA_HOME") or home / ".local" / "share") / "macondo" / "data"
    return [(macondo, "Macondo data"), (home / ".magpie" / "data", "MAGPIE data")]


def _lexica(env) -> Path | None:
    """Crab's own folder of word lists."""
    if _get(env, "CRAB_LEXICA_DIR"):
        return _get(env, "CRAB_LEXICA_DIR")
    home = _home(env)
    if WINDOWS:
        data = _get(env, "LOCALAPPDATA")
    elif MACOS:
        data = home / "Library" / "Application Support" if home else None
    else:
        data = _get(env, "XDG_DATA_HOME") or (home / ".local" / "share" if home else None)
    return data / "crab" / "lexica" if data else None


def nwl23(env=None) -> tuple[Path, Path, str]:
    """(kwg, klv, source). Raises FileNotFoundError naming where it looked."""
    env = os.environ if env is None else env
    if _get(env, "CRAB_KWG") and _get(env, "CRAB_KLV"):
        return _get(env, "CRAB_KWG"), _get(env, "CRAB_KLV"), "CRAB_KWG and CRAB_KLV"
    if _get(env, "CRAB_DATA"):
        found = _folder(_get(env, "CRAB_DATA"))
        if not found:
            raise FileNotFoundError(f"CRAB_DATA={_get(env, 'CRAB_DATA')} has no {KWG.as_posix()} and {KLV.as_posix()}")
        return (*found, "CRAB_DATA")
    c = cache(env)
    file = c / "pipeline.toml" if c else None
    if file and file.is_file():
        text = file.read_text(encoding="utf-8")
        kwg, klv, data = setting(text, "kwg"), setting(text, "klv"), setting(text, "data")
        if kwg and klv:
            return Path(kwg), Path(klv), str(file)
        if data:
            found = _folder(Path(data))
            if not found:
                raise FileNotFoundError(f"data = {data} in {file} has no {KWG.as_posix()} and {KLV.as_posix()}")
            return (*found, str(file))
    looked = []
    for d, what in _defaults(env) + ([(c / "NWL23", "cache")] if c else []):
        found = _folder(d)
        if found:
            return (*found, what)
        looked.append(str(d))
    own = _lexica(env)
    if own:
        k, l = own / "NWL23.kwg", own / "NWL23.klv2"
        if k.is_file() and l.is_file():
            return k, l, "Crab's own folder"
        looked.append(str(own))
    raise FileNotFoundError("no NWL23 files: run `crab fetch NWL23`, or set CRAB_DATA to a data folder "
                            f"(or CRAB_KWG and CRAB_KLV); looked in {', '.join(looked)}")


def private_file(env=None) -> Path | None:
    """$CRAB_SEED_DOMAINS, else <cache>/private/seed-domains.json: confirmation seeds and
    labels that never enter the source tree. crab_arena's `seed_domains` reads the same file."""
    env = os.environ if env is None else env
    if _get(env, "CRAB_SEED_DOMAINS"):
        return _get(env, "CRAB_SEED_DOMAINS")
    c = cache(env)
    return c / "private" / "seed-domains.json" if c else None


def private_value(name, env=None):
    """The private value registered under name, or None when the file or name is absent."""
    import json
    f = private_file(env)
    if not f or not f.is_file():
        return None
    return json.loads(f.read_text(encoding="utf-8")).get(name)


if __name__ == "__main__":
    k, l, why = nwl23()
    print(f"cache {cache()}\nkwg   {k}\nklv   {l}\nfrom  {why}")
