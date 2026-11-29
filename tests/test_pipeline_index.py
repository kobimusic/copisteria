from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from copisteria.pipeline import index


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.urls.append(dict(attrs)["href"])


def test_index_links_resolve_to_files_with_url_punctuation(tmp_path):
    stem = "小夜曲 #2 & variations 50%"
    row = {"page": stem, "staves": 1, "systems": 1, "symbols": 4, "changes": 0}
    expected = [f"{stem}.html", f"{stem}.musicxml"]
    for filename in expected:
        (tmp_path / filename).touch()

    index(tmp_path, [row], "evidence.pt")

    links = Links()
    links.feed((tmp_path / "index.html").read_text())
    paths = [urlsplit(url) for url in links.urls]
    assert all(not url.fragment and not url.query for url in paths)
    assert [unquote(url.path) for url in paths] == expected
    assert all((tmp_path / unquote(url.path)).is_file() for url in paths)
