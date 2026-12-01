"""The CLI should validate page selections before rendering or loading weights."""
import pytest

from copisteria import pipeline
from copisteria.vision.page import scan


@pytest.mark.parametrize(("args", "message"), [
    ([], "provide at least one page image or --pdf"),
    (["--pdf", "score.pdf", "--range", "3-1"], "positive page number or an ascending range"),
    (["--pdf", "score.pdf", "--range", "0"], "positive page number or an ascending range"),
    (["--pdf", "score.pdf", "--range", "three"], "positive page number or an ascending range"),
])
def test_invalid_input_is_a_cli_usage_error(args, message, monkeypatch, capsys):
    def not_called(*args):
        pytest.fail("Invalid input should not scan pages or load model weights")

    monkeypatch.setattr(scan, "from_pdf", not_called)
    monkeypatch.setattr(pipeline.read, "load_model", not_called)
    with pytest.raises(SystemExit) as error:
        pipeline.main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("range_args", "expected"), [([], [1]), (["--range", "2-4"], [2, 3, 4])])
def test_pdf_selection_passes_inclusive_page_range(range_args, expected, monkeypatch, tmp_path):
    from types import SimpleNamespace

    selected = []

    def fake_scan(pdf, page, out):
        selected.append(page)
        return SimpleNamespace(path=tmp_path / f"page-{page}.png")

    monkeypatch.setattr(scan, "from_pdf", fake_scan)
    monkeypatch.setattr(pipeline.read, "load_model", lambda *args: None)
    monkeypatch.setattr(pipeline, "run_page", lambda *args: {})
    monkeypatch.setattr(pipeline, "index", lambda *args: None)
    pipeline.main(["--pdf", "score.pdf", *range_args])
    assert selected == expected
