"""Import a result zip (from `gi separate --zip`, i.e. from Colab) as a finished job.

The zip holds one result folder, `<song>/job.json` + `<song>/<stem>.wav|.mp3|.peaks.json` (or the same files
at the top level). Extraction is defensive, because the zip comes from outside:

- only regular files; no absolute paths, "..", backslashes, drive letters or symlinks
- at most MAX_FILES entries and `max_bytes` uncompressed in total (checked against the headers and again
  while copying, so a lying header can't fill the disk)
- only known names are kept: job.json and <stem>.wav / .mp3 / .peaks.json for the allowlisted stems;
  everything else is skipped
- job.json must be RESULT_FORMAT with a version this code reads, and every stem it lists must have a WAV

Missing MP3s and peaks are generated, and job.json is rewritten to point at the files that exist.
"""

from __future__ import annotations

import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from ..audio import peaks as peaks_mod
from ..audio.io import decode, encode_mp3
from .layout import MANIFEST, STEM_NAMES
from .runner import RESULT_FORMAT, RESULT_VERSION

MAX_FILES = 64
CHUNK = 1024 * 1024


class ResultImportError(ValueError):
    """A zip that can't be imported. `code` is for the API: bad_zip | too_large | bad_manifest."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _allowed(name: str) -> bool:
    if name == MANIFEST:
        return True
    for suffix in (".peaks.json", ".wav", ".mp3"):
        if name.endswith(suffix):
            return name[: -len(suffix)] in STEM_NAMES
    return False


def _junk(parts: tuple[str, ...]) -> bool:
    """Files that macOS Finder adds to zips (__MACOSX/, ._resource forks, .DS_Store)."""
    return parts[0] == "__MACOSX" or parts[-1].startswith("._") or parts[-1] == ".DS_Store"


def _safe_parts(info: zipfile.ZipInfo) -> tuple[str, ...]:
    name = info.filename
    if "\\" in name or name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise ResultImportError("bad_zip", f"unsafe path in zip: {name!r}")
    parts = PurePosixPath(name).parts
    if any(p in ("..", "") for p in parts):
        raise ResultImportError("bad_zip", f"unsafe path in zip: {name!r}")
    mode = info.external_attr >> 16
    if mode and stat.S_ISLNK(mode):
        raise ResultImportError("bad_zip", f"symlink in zip: {name!r}")
    return parts


def _members(zf: zipfile.ZipFile, max_bytes: int) -> dict[str, zipfile.ZipInfo]:
    """Map of kept file name -> entry, after the safety checks."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > MAX_FILES:
        raise ResultImportError("bad_zip", f"zip has {len(infos)} files (max {MAX_FILES})")
    if sum(i.file_size for i in infos) > max_bytes:
        raise ResultImportError("too_large", f"zip unpacks to more than {max_bytes // (1024 * 1024)} MB")
    paths = [(_safe_parts(i), i) for i in infos]
    paths = [(parts, i) for parts, i in paths if not _junk(parts)]
    # one optional top folder (gi separate --zip writes <song>/...): strip it if every entry shares it
    tops = {parts[0] for parts, _ in paths if len(parts) > 1}
    strip = len(tops) == 1 and all(len(parts) == 2 for parts, _ in paths)
    kept: dict[str, zipfile.ZipInfo] = {}
    for parts, info in paths:
        rel = parts[1:] if strip else parts
        if len(rel) != 1 or not _allowed(rel[0]):
            continue   # nested folders, readme files, __MACOSX/... : ignored
        if rel[0] in kept:
            raise ResultImportError("bad_zip", f"duplicate file in zip: {rel[0]!r}")
        kept[rel[0]] = info
    return kept


def _extract(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path, budget: list[int]) -> None:
    with zf.open(info) as src, open(dest, "wb") as out:
        while chunk := src.read(CHUNK):
            budget[0] -= len(chunk)
            if budget[0] < 0:
                raise ResultImportError("too_large", "zip unpacks to more than its headers say")
            out.write(chunk)


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ResultImportError("bad_manifest", f"job.json is not valid JSON: {err}") from None
    if not isinstance(manifest, dict) or manifest.get("format") != RESULT_FORMAT:
        raise ResultImportError("bad_manifest", f"job.json is not a {RESULT_FORMAT} file")
    version = manifest.get("version")
    if not isinstance(version, int) or version < 1 or version > RESULT_VERSION:
        raise ResultImportError("bad_manifest", f"job.json version {version!r} is not supported "
                                           f"(this app reads 1..{RESULT_VERSION}); update the app")
    if not isinstance(manifest.get("stems"), list) or not manifest["stems"]:
        raise ResultImportError("bad_manifest", "job.json lists no stems")
    return manifest


def import_result(zip_path: Path, dest: Path, *, max_bytes: int, mp3: bool = True, peaks: bool = True,
                  sample_rate: int = 44100) -> dict[str, Any]:
    """Unpack `zip_path` into the (new, empty) folder `dest`, fill in MP3s/peaks, return the manifest.
    On any error `dest` is removed and ResultImportError is raised."""
    try:
        try:
            zf = zipfile.ZipFile(zip_path)
        except (zipfile.BadZipFile, OSError):
            raise ResultImportError("bad_zip", "not a zip file") from None
        with zf:
            members = _members(zf, max_bytes)
            if MANIFEST not in members:
                raise ResultImportError("bad_manifest", "no job.json in the zip (expected a `gi separate --zip` result)")
            dest.mkdir(parents=True, exist_ok=True)
            budget = [max_bytes]
            _extract(zf, members[MANIFEST], dest / MANIFEST, budget)
            manifest = read_manifest(dest / MANIFEST)
            stems = []
            for entry in manifest["stems"]:
                name = entry.get("name") if isinstance(entry, dict) else None
                if name not in STEM_NAMES:
                    raise ResultImportError("bad_manifest", f"unknown stem {name!r} in job.json")
                if f"{name}.wav" not in members:
                    raise ResultImportError("bad_manifest", f"{name}.wav is missing from the zip")
                for fname in (f"{name}.wav", f"{name}.mp3", f"{name}.peaks.json"):
                    if fname in members:
                        _extract(zf, members[fname], dest / fname, budget)
                stems.append(dict(entry))
        for entry in stems:
            name = entry["name"]
            wav = dest / f"{name}.wav"
            entry["wav"] = wav.name
            if (dest / f"{name}.mp3").exists():
                entry["mp3"] = f"{name}.mp3"
            elif mp3:
                entry["mp3"] = encode_mp3(wav, dest / f"{name}.mp3").name
            else:
                entry.pop("mp3", None)
            if (dest / f"{name}.peaks.json").exists():
                entry["peaks"] = f"{name}.peaks.json"
            elif peaks:
                entry["peaks"] = peaks_mod.write(dest / f"{name}.peaks.json", decode(wav, sample_rate),
                                                 sample_rate).name
            else:
                entry.pop("peaks", None)
        manifest["stems"] = stems
        (dest / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except ResultImportError:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    except Exception as err:
        shutil.rmtree(dest, ignore_errors=True)
        raise ResultImportError("bad_zip", f"could not import: {type(err).__name__}: {err}") from err
