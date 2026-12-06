from datetime import date

import httpx

from lazarus import sources

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2610.00385v2</id>
    <title>FAER: A Negative-Result Audit of
      Trajectory Replay</title>
    <summary>We failed to reproduce the reported gains; the method does not generalize.</summary>
    <published>2026-09-30T10:00:00Z</published>
    <author><name>Miaobo  Hu</name></author>
    <author><name>Shuhao Hu</name></author>
    <link href="https://arxiv.org/pdf/2610.00385v2" rel="related" title="pdf"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2611.00001v1</id>
    <title>A New Benchmark</title>
    <summary>We introduce a benchmark.</summary>
    <published>2026-11-01T10:00:00Z</published>
  </entry>
</feed>"""


def test_query_restricts_categories_phrases_and_dates():
    q = sources.build_query(date(2026, 9, 5), date(2026, 12, 5), ["negative result"])
    assert "cat:cs.LG" in q and 'abs:"negative result"' in q
    assert "submittedDate:[202609050000 TO 202612052359]" in q


def test_parse_feed_and_score():
    papers = sources.parse_feed(FEED)
    assert [p.arxiv_id for p in papers] == ["2610.00385", "2611.00001"]
    assert papers[0].title == "FAER: A Negative-Result Audit of Trajectory Replay"
    assert papers[0].pdf_url == "https://arxiv.org/pdf/2610.00385v2"
    assert papers[1].pdf_url == "https://arxiv.org/pdf/2611.00001"
    assert sources.score(papers[0]) >= 7 and sources.score(papers[1]) == 0


def test_search_ranks_by_score_and_download_skips_non_pdfs(tmp_path):
    def handler(request):
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, text=FEED)
        if "2610.00385" in str(request.url):
            return httpx.Response(200, content=b"%PDF-1.7 paper")
        return httpx.Response(200, text="<html>captcha</html>")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    papers = sources.search(date(2026, 9, 5), date(2026, 12, 5), http=http, pause_s=0)
    assert papers[0].arxiv_id == "2610.00385"
    paths = sources.download(papers, tmp_path, http=http, pause_s=0)
    assert [p.name for p in paths] == ["2610.00385.pdf"]
    assert len((tmp_path / "manifest.jsonl").read_text().splitlines()) == 1


def test_authors_and_arxiv_ids():
    papers = sources.parse_feed(FEED)
    assert papers[0].authors == ["Miaobo Hu", "Shuhao Hu"] and papers[1].authors == []
    assert sources.arxiv_id_from_path("data/papers/2610.00385.pdf") == "2610.00385"
    assert sources.arxiv_id_from_path("data/papers/2610.00385v2.pdf") == "2610.00385"
    assert sources.arxiv_id_from_path("/tmp/imagenetv2_p6.pdf") is None


def test_fetch_metadata_by_id():
    seen = []

    def handler(request):
        seen.append(request.url.params["id_list"])
        return httpx.Response(200, text=FEED)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    found = sources.fetch_metadata(["2610.00385", "2611.00001"], http=http, pause_s=0)
    assert seen == ["2610.00385,2611.00001"] and found["2610.00385"].authors[0] == "Miaobo Hu"
