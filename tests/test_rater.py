import json

import pandas as pd

from assay import design_audit, rater_html, rater_items, write_design
from assay.rater import escape_text, rater_page


def test_rater_app_is_branded_offline_and_blind(standard_corpus):
    design = design_audit(standard_corpus, 8, allocation="equal", seed=7)
    page = rater_html(design)
    assert "[•]" in page and "Instrument Serif" in page
    for color in ("#1C0911", "#6B1136", "#F7EEEA", "#FFF6F3"):
        assert color in page
    assert "localStorage" in page
    assert "keydown" in page
    assert "Download sheet.csv" in page
    assert '["trace_id", "rater_label", "confidence", "notes"]' in page
    assert "rater.html" not in page  # the page does not need to link to itself

    # Real trace ids, strata, and key column names never appear.
    for real_id in standard_corpus.traces["trace_id"].astype(str):
        assert real_id not in page
    for forbidden in ("K=1,S=1", "K=2,S=2", "K=4,S=3", "prompt_id", "blind_id", "stratum"):
        assert forbidden not in page

    # Every blind id appears, along with the blinded text.
    for blind in design.sheet["trace_id"].astype(str):
        assert blind in page
    assert "response text for" in page
    assert "problem for" in page
    assert rater_page(design) == page


def test_rater_items_have_only_blind_public_fields(standard_corpus):
    design = design_audit(standard_corpus, 6, allocation="equal", seed=3)
    items = rater_items(design)
    assert len(items) == len(design.sheet)
    assert [item["id"] for item in items] == design.sheet["trace_id"].tolist()
    for item in items:
        assert set(item) == {"id", "problem", "reference", "response"}
        assert item["problem"].startswith("problem for")
        assert item["reference"] == "42"
        assert item["response"].startswith("response text for")
    payload = json.dumps({"session": "x", "items": items})
    for real_id in standard_corpus.traces["trace_id"].astype(str):
        assert real_id not in payload


def test_rater_app_escapes_script_closing_text(standard_corpus):
    pool = pd.DataFrame(
        {
            "problem": ['</script><script>alert("pwned")</script>'],
            "reference": ["ok"],
            "response": ["</script>"],
            "gold": [1],
        }
    )
    design = design_audit(standard_corpus, 4, seed=1, seed_items=pool, n_seeds=1)
    page = rater_html(design)
    assert "</script><script>" not in page
    assert "<\\/script>" in page
    assert escape_text("<b>hi</b>") == "&lt;b&gt;hi&lt;/b&gt;"


def test_write_design_writes_rater_app_and_keeps_path_keys(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 8, allocation="equal", seed=4, looks=2)
    paths = write_design(design, tmp_path / "out")
    assert set(paths) == {"sheet", "key", "design", "responses", "instructions"}
    assert "rater" not in paths
    rater_path = tmp_path / "out" / "rater.html"
    assert rater_path.exists()
    text = rater_path.read_text(encoding="utf-8")
    assert text == rater_html(design)
    assert "rater.html" in (tmp_path / "out" / "RATER_INSTRUCTIONS.md").read_text(encoding="utf-8")
    # The private key and look assignments are not in the rater app.
    key = pd.read_csv(paths["key"], dtype={"trace_id": str, "blind_id": str})
    assert key["trace_id"].astype(str).tolist()
    for real_id in key["trace_id"].astype(str):
        assert real_id not in text
    assert "look" not in rater_items(design)[0]
