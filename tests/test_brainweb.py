"""Offline tests for file discovery, checksums and the pilot gate."""

from email.message import Message
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest

from mri_denoising import brainweb as bw


def test_approved_file_discovery():
    assert bw.filename(5) == "t1_icbm_normal_1mm_pn5_rf0.mnc.gz"
    assert bw.filename(None) == "phantom_1.0mm_normal_crisp.mnc.gz"
    assert len(bw.checksums()) == 7
    with pytest.raises(ValueError, match="Unapproved"):
        bw.filename(2)


def test_sha256_and_corruption_detection(tmp_path):
    path = tmp_path / "test"
    path.write_bytes(b"abc")
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert bw.sha256(path) == digest
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bw.validate_file(path, 0, digest)


@pytest.mark.parametrize(
    ("name", "mime", "body", "length", "error"),
    [
        (bw.filename(0), "text/html", b"<html>", 6, "binary"),
        (bw.filename(0), "application/octet-stream", b"<html>", 6, "gzip"),
        (bw.filename(5), "application/octet-stream", b"wrong file", 10, "filename"),
        (bw.filename(0), "application/octet-stream", b"\x1f\x8b", 123, "Incomplete"),
    ],
)
def test_bad_response_never_becomes_raw_data(
    tmp_path, monkeypatch, name, mime, body, length, error
):
    def fake_download(url, data, timeout):
        assert url == bw.ENDPOINT
        form = parse_qs(data.decode(), keep_blank_values=True)
        assert form["do_download_alias"] == ["T1 ICBM normal 1mm pn0 rf0"]
        for field in ("who_name", "who_email", "who_institution"):
            assert form[field] == [""]
        response = BytesIO(body)
        response.status = 200
        response.geturl = lambda: url
        response.headers = Message()
        response.headers["Content-Type"] = mime
        response.headers["Content-Length"] = str(length)
        response.headers["Content-Disposition"] = f"attachment; filename={name}"
        return response

    monkeypatch.setattr(bw, "urlopen", fake_download)
    with pytest.raises(ValueError, match=error):
        bw.acquire(tmp_path / bw.filename(0), 0, "unused")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", ["complete", "verify"])
def test_no_fetch_without_pilot_in_configured_folder(tmp_path, monkeypatch, stage):
    settings = SimpleNamespace(raw_data=tmp_path / "raw", results=tmp_path / "results")
    monkeypatch.setattr(bw, "load_config", lambda: settings)
    monkeypatch.setattr(bw, "fetch", lambda n: pytest.fail("Unexpected download"))
    with pytest.raises(FileNotFoundError, match=bw.filename(0)):
        bw.run(stage)
    folder = settings.raw_data / "brainweb"
    folder.mkdir(parents=True)
    pilot = folder / bw.filename(0)
    pilot.write_bytes(b"wrong content")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bw.run(stage)
    assert pilot.read_bytes() == b"wrong content"
