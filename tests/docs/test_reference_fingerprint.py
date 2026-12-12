"""Documentation receipts must survive Git's platform newline conversion."""

from docs.scripts.check_reference_examples import implementation_fingerprint


def test_implementation_fingerprint_ignores_checkout_line_endings(tmp_path):
    library = tmp_path / "nampy" / "model.py"
    checker = tmp_path / "docs" / "scripts" / "check_reference_examples.py"
    for path in (library, checker):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first = 1\nsecond = 2\n")
    expected = implementation_fingerprint(tmp_path)
    library.write_bytes(b"first = 1\r\nsecond = 2\r\n")
    checker.write_bytes(b"first = 1\r\nsecond = 2\n")
    assert implementation_fingerprint(tmp_path) == expected
    library.write_bytes(b"first = 1\rsecond = 2\r")
    assert implementation_fingerprint(tmp_path) == expected
    library.write_bytes(b"first = 3\nsecond = 2\n")
    assert implementation_fingerprint(tmp_path) != expected


def test_implementation_fingerprint_retains_paths_and_checker_content(tmp_path):
    library = tmp_path / "nampy" / "model.py"
    library.parent.mkdir()
    library.write_bytes(b"value = 1\n")
    original = implementation_fingerprint(tmp_path)
    library.rename(library.with_name("other.py"))
    renamed = implementation_fingerprint(tmp_path)
    assert renamed != original
    checker = tmp_path / "docs" / "scripts" / "check_reference_examples.py"
    checker.parent.mkdir(parents=True)
    checker.write_bytes(b"value = 1\n")
    assert implementation_fingerprint(tmp_path) != renamed
