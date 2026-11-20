"""Supported files inside archives: .zip, .rar, .7z, .tar, .tar.gz / .tgz, and single gzipped files.

Each member whose extension rngdetect reads is copied, one at a time, to a private temporary file
and passed to that type's reader; nested archives are opened up to MAX_DEPTH levels. Sequences
are relabelled so their file reads `<archive>::<member>` (`a.zip::inner.tgz::x.csv` when nested),
which `local_path` turns back into a real file for later steps (cell mapping, replay).

Archive contents are untrusted. Members are never extracted under their own names (so `../`,
absolute paths and links cannot escape), only read into files this module names; tar links and
devices are not read. Size caps stop decompression bombs: MAX_MEMBER_BYTES per member and
MAX_TOTAL_BYTES per archive, both checked while copying, not trusted from the header. Encrypted
members and anything over the caps are skipped and recorded in SKIPPED; macOS resource forks
(`__MACOSX/`, `._x`) are skipped without a record.

Readers: .zip, .tar* and .gz with the standard library; .rar with `unrar`; .7z with `7z`. Neither
binary is allowed to prompt for a password (`-p-` / `-p`, stdin closed).
"""

from __future__ import annotations

import atexit
import gzip
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .model import Sequence

ARCHIVE_EXTS = {".zip", ".rar", ".7z", ".tar", ".tgz", ".gz"}
SEP = "::"
MAX_DEPTH = 2                       # archive inside archive inside archive: not opened
MAX_MEMBERS = 5000                  # supported members read per archive
MAX_MEMBER_BYTES = 512 << 20
MAX_TOTAL_BYTES = 2 << 30
TOOL_TIMEOUT_S = 300
_CHUNK = 1 << 20

SKIPPED: list[tuple[str, str]] = []          # (member ref, reason) since the caller last cleared it


@dataclass
class Member:
    name: str
    size: int                       # as the archive header states it (checked again while copying)
    encrypted: bool = False


class _TooBig(Exception):
    pass


def kind(path: str | Path) -> str | None:
    """'zip' | 'rar' | '7z' | 'tar' | 'gz' from the name ('.tar.gz' and '.tgz' are tar; a '.gz'
    that holds a tar stream is tar too), None for anything else."""
    n = Path(path).name.lower()
    if n.endswith(".zip"):
        return "zip"
    if n.endswith(".rar"):
        return "rar"
    if n.endswith(".7z"):
        return "7z"
    if n.endswith((".tar", ".tgz", ".tar.gz")):
        return "tar"
    if n.endswith(".gz"):
        try:
            if tarfile.is_tarfile(path):
                return "tar"
        except (OSError, EOFError, tarfile.TarError):
            pass
        return "gz"
    return None


def _norm(name: str) -> PurePosixPath:
    return PurePosixPath(name.replace("\\", "/"))


def _suffix(name: str) -> str:
    """The member's type for dispatch: '.tar.gz' members count as archives through '.gz'."""
    return _norm(name).suffix.lower()


def _limited_copy(src, dst: Path, limit: int) -> int:
    n = 0
    with open(dst, "wb") as fh:
        while chunk := src.read(_CHUNK):
            n += len(chunk)
            if n > limit:
                raise _TooBig
            fh.write(chunk)
    return n


def _run_tool_copy(cmd: list[str], dst: Path, limit: int) -> int:
    import threading
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    # the copy below blocks on the tool's output, so a stalled unrar/7z is killed by a timer
    killer = threading.Timer(TOOL_TIMEOUT_S, proc.kill)
    killer.daemon = True
    killer.start()
    try:
        n = _limited_copy(proc.stdout, dst, limit)
        if proc.wait(timeout=TOOL_TIMEOUT_S) != 0:
            raise OSError(f"{cmd[0]} exit {proc.returncode}")
        return n
    finally:
        killer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


class _Archive:
    """One open archive: `members()` then `copy(member, dst, limit)`, in listing order (a
    compressed tar is read forward once instead of re-decompressed per member)."""

    def __init__(self, path: Path, name: str | None = None):
        self.path = Path(path)
        self.name = name or self.path.name             # the archive's own name (a nested one sits in a temp file)
        self.kind = kind(path)
        self._zip = self._tar = None
        self._tar_info: dict[str, tarfile.TarInfo] = {}
        if self.kind == "zip":
            self._zip = zipfile.ZipFile(self.path)
        elif self.kind == "tar":
            self._tar = tarfile.open(self.path, "r:*")
        elif self.kind is None:
            raise ValueError(f"not an archive: {self.path.name}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in (self._zip, self._tar):
            if h is not None:
                h.close()

    def members(self) -> list[Member]:
        if self.kind == "zip":
            return [Member(i.filename, i.file_size, bool(i.flag_bits & 0x1))
                    for i in self._zip.infolist() if not i.is_dir()]
        if self.kind == "tar":
            out = []
            for ti in self._tar:                       # regular files only: no links, devices, fifos
                if ti.isfile():
                    self._tar_info[ti.name] = ti
                    out.append(Member(ti.name, ti.size))
            return out
        if self.kind == "gz":
            name = self.name[:-3] if self.name.lower().endswith(".gz") else self.name
            return [Member(name, 0)]                   # size unknown up front; the copy cap applies
        if self.kind == "rar":
            return _rar_members(self.path)
        return _7z_members(self.path)

    def copy(self, name: str, dst: Path, limit: int) -> int:
        if self.kind == "zip":
            with self._zip.open(name) as src:
                return _limited_copy(src, dst, limit)
        if self.kind == "tar":
            ti = self._tar_info.get(name) or self._tar.getmember(name)
            src = self._tar.extractfile(ti)
            if src is None:
                raise OSError("not a regular file")
            with src:
                return _limited_copy(src, dst, limit)
        if self.kind == "gz":
            with gzip.open(self.path, "rb") as src:
                return _limited_copy(src, dst, limit)
        if self.kind == "rar":
            return _run_tool_copy(["unrar", "p", "-inul", "-p-", "-cfg-", "--", str(self.path), name], dst, limit)
        # 7z: -spd = member names are literal, not wildcards; -p with no value = no password, no prompt
        return _run_tool_copy(["7z", "e", "-so", "-bd", "-p", "-spd", "--", str(self.path), name], dst, limit)


def _key_value_blocks(text: str, start_key: str, sep: str) -> list[dict[str, str]]:
    blocks, cur = [], {}
    for line in text.splitlines():
        key, s, val = line.strip().partition(sep)
        if not s:
            continue
        key = key.strip()
        if key == start_key and cur:
            blocks.append(cur)
            cur = {}
        cur[key] = val.strip()
    if cur:
        blocks.append(cur)
    return blocks


def _int(s: str | None) -> int:
    try:
        return int(s or 0)
    except ValueError:
        return 0


def _rar_members(path: Path) -> list[Member]:
    r = subprocess.run(["unrar", "lt", "-p-", "-cfg-", "--", str(path)], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=TOOL_TIMEOUT_S)
    out = [Member(b["Name"], _int(b.get("Size")), "encrypted" in b.get("Flags", "").lower())
           for b in _key_value_blocks(r.stdout.decode("utf-8", "replace"), "Name", ": ")
           if b.get("Name") and b.get("Type", "File") == "File"]
    if r.returncode != 0 and not out:
        raise OSError(f"unrar could not list {path.name} (exit {r.returncode})")
    return out


def _7z_members(path: Path) -> list[Member]:
    r = subprocess.run(["7z", "l", "-slt", "-ba", "-p", "--", str(path)], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=TOOL_TIMEOUT_S)
    out = [Member(b["Path"], _int(b.get("Size")), b.get("Encrypted") == "+")
           for b in _key_value_blocks(r.stdout.decode("utf-8", "replace"), "Path", " = ")
           if b.get("Path") and b.get("Folder", "-") != "+" and "D" not in b.get("Attributes", "").split(" ")[0]]
    if r.returncode != 0 and not out:
        raise OSError(f"7z could not list {path.name} (exit {r.returncode})")
    return out


def members(path: str | Path) -> list[Member]:
    with _Archive(Path(path)) as a:
        return a.members()


def _copy_member(archive: Path, name: str, dst: Path, limit: int) -> int:
    """Copy one member's bytes to `dst`; raises _TooBig past `limit` bytes."""
    with _Archive(Path(archive)) as a:
        if a.kind == "tar":
            a.members()
        return a.copy(name, dst, limit)


def _junk(name: str) -> bool:
    p = _norm(name)
    return "__MACOSX" in p.parts or p.name.startswith("._") or p.name in (".DS_Store", "Thumbs.db")


def readable(name: str) -> bool:
    from .registry import SUPPORTED
    return not _junk(name) and _suffix(name) in SUPPORTED


def _rebase(seqs: list[Sequence], tmp: str, ref: str) -> None:
    for s in seqs:
        p = s.provenance
        if p.file == tmp:
            p.file = ref
        elif p.file.startswith(tmp + SEP):                 # from a nested archive
            p.file = ref + p.file[len(tmp):]
        p.extra.setdefault("archive", ref.split(SEP, 1)[0])


def _tmp_name(k: int, name: str) -> str:
    # keep the inner extension of 'x.csv.gz' so the gunzipped member is still recognised
    sufs = [x.lower() for x in _norm(name).suffixes]
    suf = "".join(sufs[-2:]) if len(sufs) >= 2 and sufs[-1] == ".gz" and len(sufs[-2]) <= 9 else _suffix(name)
    return f"m{k}{suf}"


def extract(path: str | Path, _depth: int = 0, _name: str | None = None) -> list[Sequence]:
    """Sequences from every supported member of the archive at `path`."""
    from . import registry
    path = Path(path)
    out: list[Sequence] = []
    total = n_read = 0
    with tempfile.TemporaryDirectory(prefix="rngdetect-arc-") as td, _Archive(path, _name) as arc:
        for k, m in enumerate(arc.members()):
            if not readable(m.name):
                continue
            ref = f"{path}{SEP}{m.name}"
            nested = _suffix(m.name) in ARCHIVE_EXTS
            if m.encrypted:
                SKIPPED.append((ref, "encrypted"))
                continue
            if nested and _depth + 1 >= MAX_DEPTH:
                SKIPPED.append((ref, "nested too deep"))
                continue
            if n_read >= MAX_MEMBERS:
                SKIPPED.append((ref, "member limit"))
                continue
            budget = min(MAX_MEMBER_BYTES, MAX_TOTAL_BYTES - total)
            if m.size > budget:
                SKIPPED.append((ref, "too large"))
                continue
            tmp = Path(td) / _tmp_name(k, m.name)
            try:
                total += arc.copy(m.name, tmp, budget)
            except _TooBig:
                SKIPPED.append((ref, "too large"))
                tmp.unlink(missing_ok=True)
                continue
            except Exception as e:  # noqa: BLE001  (one bad member must not lose the others)
                SKIPPED.append((ref, f"unreadable: {type(e).__name__}"))
                tmp.unlink(missing_ok=True)
                continue
            n_read += 1
            try:
                seqs = extract(tmp, _depth + 1, _norm(m.name).name) if nested else registry.extract(tmp, raise_errors=True)
            except Exception as e:  # noqa: BLE001
                SKIPPED.append((ref, f"reader failed: {type(e).__name__}"))
                seqs = []
            _rebase(seqs, str(tmp), ref)
            out.extend(seqs)
            tmp.unlink(missing_ok=True)
    return out


_CACHE: dict[str, Path] = {}
_CACHE_DIR: Path | None = None


def local_path(ref: str) -> Path:
    """A real file for `a.zip::dir/x.csv` (any nesting), extracted once per process into a private
    temporary folder that is removed at exit. A plain path is returned as it is."""
    global _CACHE_DIR
    if SEP not in ref:
        return Path(ref)
    if ref in _CACHE and _CACHE[ref].exists():
        return _CACHE[ref]
    if _CACHE_DIR is None:
        _CACHE_DIR = Path(tempfile.mkdtemp(prefix="rngdetect-members-"))
        atexit.register(shutil.rmtree, _CACHE_DIR, True)
    parent, name = ref.rsplit(SEP, 1)
    dst = _CACHE_DIR / _tmp_name(len(_CACHE), name)
    _copy_member(local_path(parent), name, dst, MAX_MEMBER_BYTES)
    _CACHE[ref] = dst
    return dst
