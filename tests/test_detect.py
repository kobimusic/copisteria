import json
from types import SimpleNamespace

from PIL import Image

from copisteria import detect, pipeline
from copisteria.detect import imgsz_for, measure_space, staff_space


def measures(sp, n=8, conf=0.9):
    return [{"cls": "measure", "conf": conf, "xyxy": [0, 100 * k, 200, 100 * k + 4 * sp]} for k in range(n)]


def test_measure_boxes_give_a_quarter_of_their_median_height():
    assert measure_space(measures(9.0) + measures(30.0, n=3)) == 9.0
    assert measure_space(measures(9.0, conf=0.3)) == 0.0                 # unsure boxes say nothing
    assert measure_space([{"cls": "note_quarter", "conf": 0.9, "xyxy": [0, 0, 10, 10]}]) == 0.0


def test_the_inks_staff_space_stands_while_the_measure_boxes_agree():
    assert staff_space(8.6, 8.7) == 8.6
    assert staff_space(8.6, 0.0) == 8.6                                  # no measure boxes: nothing to check it by


def test_a_staff_space_the_line_finder_reads_at_half_or_twice_is_the_measure_boxes():
    assert staff_space(4.87, 8.90) == 8.90                               # half the spacing: read far too large
    assert staff_space(42.9, 9.07) == 9.07                               # a multiple: read far too small
    assert staff_space(0.0, 8.4) == 8.4                                  # no staves in the ink


def test_a_page_whose_ink_staff_space_is_half_is_read_at_the_measure_boxes_size(tmp_path, monkeypatch):
    monkeypatch.delenv("COPISTERIA_DETECTOR", raising=False)
    png = tmp_path / "page.png"
    Image.new("L", (1024, 1407), 255).save(png)
    sizes = []

    class Fake:
        prepare = staticmethod(lambda im, imgsz: (imgsz, 1.0))

        def run_array(self, imgsz, s):
            sizes.append(imgsz)
            return measures(8.9) if imgsz == 2048 else measures(8.9)[:2]

    monkeypatch.setattr(detect, "Detector", Fake)
    monkeypatch.setattr("copisteria.vision.page.scan.from_png", lambda p: SimpleNamespace(image=lambda: None))
    monkeypatch.setattr("copisteria.vision.page.staves.find_staves", lambda im: SimpleNamespace(spacing=4.87))
    dets, imgsz = pipeline.detections(png, want_size=True)
    assert imgsz == imgsz_for(8.9, 1407) == 1664 and sizes == [2048, 1664]
    assert json.loads((tmp_path / "page.dets_v7_1664.json").read_text()) == dets


def test_a_page_read_at_the_first_reads_size_is_read_once(tmp_path, monkeypatch):
    monkeypatch.delenv("COPISTERIA_DETECTOR", raising=False)
    png = tmp_path / "page.png"
    Image.new("L", (1024, 1400), 255).save(png)
    sizes = []

    class Fake:
        prepare = staticmethod(lambda im, imgsz: (imgsz, 1.0))

        def run_array(self, imgsz, s):
            sizes.append(imgsz)
            return measures(7.25)

    monkeypatch.setattr(detect, "Detector", Fake)
    monkeypatch.setattr("copisteria.vision.page.scan.from_png", lambda p: SimpleNamespace(image=lambda: None))
    monkeypatch.setattr("copisteria.vision.page.staves.find_staves", lambda im: SimpleNamespace(spacing=7.25))
    _, imgsz = pipeline.detections(png, want_size=True)
    assert imgsz == 2048 and sizes == [2048]


def _note(x, y=100.0, conf=0.9, w=12.0, h=10.0, cls="note_eighth"):
    return {"cls": cls, "conf": conf, "xyxy": [x, y, x + w, y + h], "bbox": [x, y, w, h]}


def test_a_symbol_beside_a_peak_is_kept_where_the_page_bears_it_out():
    page = [_note(0), _note(40), _note(80)]

    def kept(d, obj, pc, beside_measure=False):
        return detect._held_to_page([d], [obj], [pc], [beside_measure], page) == [d]

    assert kept(_note(120), 0.95, 0.6) and kept(_note(120), 0.4, 0.95)        # one stage is really sure
    assert not kept(_note(120), 0.7, 0.7)                                     # neither is: a smudge, a finger number
    assert kept(_note(120), 0.4, 0.7, beside_measure=True)                    # hidden by a bar's own box (#15)
    assert not kept(_note(120, w=40.0), 0.95, 0.95)                           # not the size its class has here
    assert not kept(_note(42), 0.95, 0.95)                                    # a note is already read there
    assert not kept(_note(120, cls="dynam_f"), 0.95, 0.95)                    # only notes, rests and accidentals


def test_a_note_in_the_middle_of_its_bar_that_was_named_a_measure():
    import torch
    heights = torch.tensor([80.0, 78.0, 82.0, 33.0])
    assert detect._too_low(heights, torch.tensor([True, True, True, True])).tolist() == [False, False, False, True]
    assert not detect._too_low(heights, torch.zeros(4, dtype=torch.bool)).any()      # no measure to compare with
    # Its box is a mean of the note's and the measure's: the centre is right, the size is not.
    page = [_note(0), _note(40), _note(80)]
    wide = _note(120, y=95.0, w=60.0, h=20.0)
    assert detect._held_to_page([wide], [1.0], [1.0], [True], page) == []
    [note] = detect._held_to_page([wide], [1.0], [1.0], [True], page, [True])
    assert note["xyxy"] == [144.0, 100.0, 156.0, 110.0] and note["cls"] == "note_eighth"
    assert detect._held_to_page([_note(30, y=95.0, w=30.0, h=20.0)], [1.0], [1.0], [True], page, [True]) == []   # there already
