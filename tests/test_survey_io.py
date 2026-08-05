from hifuku import survey_io


def test_provenance_has_required_fields():
    p = survey_io._provenance(device="cpu", author=None)
    for k in ("author", "hostname", "os", "python_version", "numba_version",
              "cuda_version", "hifuku_version", "git_sha", "timestamp", "argv"):
        assert k in p and isinstance(p[k], str)
    assert p["cuda_version"] == "cpu"          # device="cpu"


def test_provenance_author_override():
    assert survey_io._provenance("cpu", "ada")["author"] == "ada"


def test_sha256_of_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    import hashlib
    assert survey_io._sha256(f) == hashlib.sha256(b"hello").hexdigest()
