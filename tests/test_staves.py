"""Staff grouping regression test: overlapping phantom staves are rejected."""
from __future__ import annotations

from copisteria.vision.page.staves import Line, group_staves


def test_overlapping_phantom_staff_is_rejected():
    def staff(y0: float, score: float) -> list[Line]:
        return [Line(y=y0 + k * 10.0, x0=50, x1=950, thickness=2, score=score) for k in range(5)]

    lines = sorted(staff(100.0, 0.96) + staff(124.0, 0.72) + staff(220.0, 0.94), key=lambda ln: ln.y)
    assert [round(st.top, 1) for st in group_staves(lines)] == [100.0, 220.0]
