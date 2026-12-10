from __future__ import annotations

import json
import stat
import zipfile
from pathlib import Path

import pytest
from app.jobs.importer import MAX_FILES, ResultImportError, import_result
from app.jobs.runner import RESULT_VERSION, process, write_zip
from app.pipeline import PipelineOptions
from app.separators import Registry

MB = 1024 * 1024


@pytest.fixture(scope="module")
def result_dir(tmp_path_factory, cfg, song_mp3) -> Path:
    """A `gi separate --fake` style result with WAVs and job.json only (no MP3s or peaks)."""
    out = tmp_path_factory.mktemp("res") / "My_Song"
    opts = PipelineOptions.from_config(cfg, ukulele=True)
    process(song_mp3, out, opts, Registry(cfg, fake=True), cfg, mp3=False, peaks=False, fake=True)
    return out


def zip_of(folder: Path, dest: Path, prefix: str | None = "My_Song", extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(dest, "w") as zf:
        for f in sorted(folder.iterdir()):
            zf.write(f, f"{prefix}/{f.name}" if prefix else f.name)
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return dest


def test_import_fills_in_mp3_and_peaks(tmp_path, result_dir):
    zp = write_zip(result_dir, tmp_path / "r.zip", prefix="My_Song")   # exactly what `gi separate --zip` writes
    dest = tmp_path / "job"
    manifest = import_result(zp, dest, max_bytes=100 * MB)
    names = [s["name"] for s in manifest["stems"]]
    assert names == ["guitar", "ukulele", "rest"]
    for s in manifest["stems"]:
        assert (dest / s["wav"]).is_file() and (dest / s["mp3"]).is_file() and (dest / s["peaks"]).is_file()
    assert json.loads((dest / "job.json").read_text())["stems"] == manifest["stems"]


def test_import_flat_zip_and_finder_junk(tmp_path, result_dir):
    junk = {"__MACOSX/My_Song/._guitar.wav": b"x", "My_Song/.DS_Store": b"x", "My_Song/README.txt": b"hi"}
    zp = zip_of(result_dir, tmp_path / "r.zip", extra=junk)
    manifest = import_result(zp, tmp_path / "a", max_bytes=100 * MB, mp3=False, peaks=False)
    assert len(manifest["stems"]) == 3 and not (tmp_path / "a" / "README.txt").exists()
    zp = zip_of(result_dir, tmp_path / "flat.zip", prefix=None)
    assert len(import_result(zp, tmp_path / "b", max_bytes=100 * MB, mp3=False, peaks=False)["stems"]) == 3


def _bad(zp: Path, dest: Path, code: str, max_bytes: int = 100 * MB) -> str:
    with pytest.raises(ResultImportError) as err:
        import_result(zp, dest, max_bytes=max_bytes, mp3=False, peaks=False)
    assert err.value.code == code
    assert not dest.exists()    # nothing left behind
    return err.value.message


@pytest.mark.parametrize("name", ["../evil.wav", "/abs/job.json", "My_Song\\..\\x", "C:/x/job.json", "a/../../b"])
def test_unsafe_paths_rejected(tmp_path, result_dir, name):
    zp = zip_of(result_dir, tmp_path / "r.zip", extra={name: b"x"})
    _bad(zp, tmp_path / "job", "bad_zip")


def test_symlink_rejected(tmp_path, result_dir):
    zp = zip_of(result_dir, tmp_path / "r.zip")
    info = zipfile.ZipInfo("My_Song/link")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(zp, "a") as zf:
        zf.writestr(info, "/etc/passwd")
    assert "symlink" in _bad(zp, tmp_path / "job", "bad_zip")


def test_limits(tmp_path, result_dir):
    zp = zip_of(result_dir, tmp_path / "r.zip")
    assert "MB" in _bad(zp, tmp_path / "job", "too_large", max_bytes=1000)
    many = {f"My_Song/f{i}.txt": b"" for i in range(MAX_FILES)}
    _bad(zip_of(result_dir, tmp_path / "m.zip", extra=many), tmp_path / "job", "bad_zip")
    (tmp_path / "nz.zip").write_bytes(b"not a zip")
    _bad(tmp_path / "nz.zip", tmp_path / "job", "bad_zip")


def test_manifest_checks(tmp_path, result_dir):
    manifest = json.loads((result_dir / "job.json").read_text())

    def with_manifest(m: dict | str, drop: str | None = None) -> Path:
        folder = tmp_path / "src"
        if folder.exists():
            for f in folder.iterdir():
                f.unlink()
        folder.mkdir(exist_ok=True)
        for f in result_dir.iterdir():
            if f.name not in ("job.json", drop):
                (folder / f.name).write_bytes(f.read_bytes())
        (folder / "job.json").write_text(m if isinstance(m, str) else json.dumps(m))
        return zip_of(folder, tmp_path / "x.zip")

    assert "not supported" in _bad(with_manifest({**manifest, "version": RESULT_VERSION + 1}), tmp_path / "j",
                                   "bad_manifest")
    _bad(with_manifest({**manifest, "format": "other"}), tmp_path / "j", "bad_manifest")
    _bad(with_manifest("{nope"), tmp_path / "j", "bad_manifest")
    _bad(with_manifest({**manifest, "stems": [{"name": "../../x"}]}), tmp_path / "j", "bad_manifest")
    assert "ukulele.wav" in _bad(with_manifest(manifest, drop="ukulele.wav"), tmp_path / "j", "bad_manifest")
    zp = zip_of(result_dir, tmp_path / "nojob.zip")
    with zipfile.ZipFile(zp) as zf, zipfile.ZipFile(tmp_path / "nojob2.zip", "w") as out:
        for i in zf.infolist():
            if not i.filename.endswith("job.json"):
                out.writestr(i, zf.read(i))
    _bad(tmp_path / "nojob2.zip", tmp_path / "j", "bad_manifest")
