import numpy as np
import pytest
from app.audio.io import decode, write_wav
from app.audio.probe import AudioValidationError, validate

from .conftest import ffmpeg_tone

MB = 1_000_000


@pytest.mark.parametrize("ext,codec_args", [
    ("mp3", ["-c:a", "libmp3lame", "-b:a", "128k"]),
    ("wav", ["-c:a", "pcm_s16le"]),
    ("flac", ["-c:a", "flac"]),
    ("m4a", ["-c:a", "aac", "-b:a", "128k"]),
])
def test_validate_and_decode_supported_formats(tmp_path, ext, codec_args):
    path = ffmpeg_tone(tmp_path / f"tone.{ext}", 2.0, codec_args)
    info = validate(path, max_duration_s=600, max_bytes=100 * MB)
    assert info.duration_s == pytest.approx(2.0, abs=0.1)
    audio = decode(path, 44100)
    assert audio.dtype == np.float32 and audio.shape[0] == 2
    assert abs(audio.shape[1] - 2 * 44100) < 0.1 * 44100


def test_mono_is_duplicated_to_stereo(tmp_path):
    audio = decode(ffmpeg_tone(tmp_path / "mono.wav", 1.0, ["-c:a", "pcm_s16le"], channels=1))
    np.testing.assert_array_equal(audio[0], audio[1])


def test_decode_max_seconds(tmp_path):
    audio = decode(ffmpeg_tone(tmp_path / "t.flac", 3.0, ["-c:a", "flac"]), 44100, max_seconds=1.0)
    assert audio.shape[1] == 44100


def test_rejects_too_long(tmp_path):
    path = ffmpeg_tone(tmp_path / "long.flac", 3.0, ["-c:a", "flac"])
    with pytest.raises(AudioValidationError) as err:
        validate(path, max_duration_s=2, max_bytes=100 * MB)
    assert err.value.code == "too_long"


def test_rejects_too_large(tmp_path):
    path = ffmpeg_tone(tmp_path / "big.wav", 2.0, ["-c:a", "pcm_s16le"])
    with pytest.raises(AudioValidationError) as err:
        validate(path, max_duration_s=600, max_bytes=1000)
    assert err.value.code == "too_large"


def test_rejects_unsupported_codec(tmp_path):
    # ffmpeg's built-in encoder: Homebrew's ffmpeg is built without libvorbis
    path = ffmpeg_tone(tmp_path / "tone.ogg", 1.0, ["-c:a", "vorbis", "-strict", "experimental"])
    with pytest.raises(AudioValidationError) as err:
        validate(path, max_duration_s=600, max_bytes=100 * MB)
    assert err.value.code == "unsupported"


def test_rejects_non_audio(tmp_path):
    path = tmp_path / "notes.mp3"
    path.write_text("not audio at all")
    with pytest.raises(AudioValidationError) as err:
        validate(path, max_duration_s=600, max_bytes=100 * MB)
    assert err.value.code in {"corrupt", "no_audio"}


def test_write_wav_roundtrip(tmp_path):
    x = (0.5 * np.random.default_rng(0).standard_normal((2, 4410))).clip(-1, 1).astype(np.float32)
    path = write_wav(tmp_path / "out" / "x.wav", x, 44100)
    y = decode(path, 44100)
    np.testing.assert_allclose(y, x, atol=1e-5)
