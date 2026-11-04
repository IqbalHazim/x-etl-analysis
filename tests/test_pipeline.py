"""End-to-end on fake extracted data: transform -> analyze -> stats -> export -> validation."""

import json

import pandas as pd
import pytest
from conftest import CONFIG, TEMPLATE
from openpyxl import load_workbook

from xetl.analyze import run_analyze
from xetl.config import Settings
from xetl.export import run_export
from xetl.stats import run_stats
from xetl.transform import run_transform
from xetl.validation import FIELDS, draw_sample, score_validation, write_coding_sheet

POSTS = [
    ("1", "Kedai rohingya ni murah dan sedap, saya sokong #RohingyaMalaysia", None, None),
    ("2", "Macam mana boleh jual kalau tak berdaftar? #rohingyamalaysia", None, None),
    ("3", "RT @someone: Kedai ni sedap #RohingyaMalaysia", "99", None),
    ("4", "Kasihan diorang, tiada pilihan, patut dibantu #Rohingya_Malaysia", None, None),
    ("5", "=HYPERLINK(\"http://evil\") penipu #RohingyaMalaysia", None, None),
    ("6", "Cuaca panas hari ini #Rohingya #Malaysia", None, None),
    ("7", "Penipu! Busuk punya kedai, jangan beli #RohingyaMalaysia", None, None),
    ("8", "Another boat lands in Aceh #Rohingya", None, None),
    ("9", "Unrelated post #Malaysia", None, None),
    ("1", "duplicate id is dropped #RohingyaMalaysia", None, None),
]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("XETL_AUTHOR_HASH_SALT", "test-salt")
    s = Settings(data_dir=tmp_path / "data", config_dir=CONFIG, template_path=TEMPLATE)
    raw = s.stage_dir("raw", "t")
    raw.mkdir(parents=True)
    with (raw / "2026-01-05.jsonl").open("w") as f:
        for tweet_id, text, retweeted, quoted in POSTS:
            f.write(json.dumps({
                "tweet_id": tweet_id, "timestamp": "2026-01-05T03:00:00+00:00", "text": text,
                "hashtags": [], "lang": "in", "like_count": 2, "retweet_count": 1,
                "reply_count": 0, "quote_count": 0, "view_count": 50, "author_id_hash": "abc",
                "conversation_id": tweet_id, "in_reply_to_id": None, "retweeted_id": retweeted,
                "quoted_id": quoted,
            }) + "\n")  # fmt: skip
    return s


def test_pipeline(settings, hashtags, engine, rules):
    # Pin the scope so the test doesn't change when config/hashtags.yaml is edited.
    hashtags = hashtags.model_copy(
        update={"additional": ["Rohingya"], "include_split_pair": False,
                "require_malaysia_context": False}  # fmt: skip
    )
    tweets = run_transform(settings, hashtags, "t").set_index("tweet_id")
    assert len(tweets) == 9  # duplicate ID removed
    assert tweets.at["6", "hashtag_match"] == "split_pair"
    assert tweets.at["8", "hashtag_match"] == "additional"
    assert tweets.at["3", "post_type"] == "retweet"
    assert not tweets.at["9", "in_scope"]
    assert tweets.at["6", "malaysia_context"] and not tweets.at["8", "malaysia_context"]

    coded = run_analyze(settings, engine, "t")
    assert set(coded["tweet_id"]) == {"1", "2", "4", "5", "6", "7", "8"}  # no retweet, no #Malaysia-only

    strict = hashtags.model_copy(update={"require_malaysia_context": True})
    assert not run_transform(settings, strict, "t").set_index("tweet_id").at["8", "in_scope"]
    run_transform(settings, hashtags, "t")  # restore the non-strict interim data for later steps

    report = run_stats(settings, hashtags, "t").read_text()
    assert "Posts collected: **9**" in report
    assert "mentioning Malaysia (`malaysia_context`): **7**" in report
    assert "#rohingyamalaysia" in report

    if TEMPLATE.exists():
        out = run_export(settings, rules, hashtags, "t")
        wb = load_workbook(out)
        assert len(wb["Sentiment_Summary"]._charts) == 2
        assert len(wb["Legitimacy_Summary"]._charts) == 1
        assert "$C$2:$C$8" in wb["Sentiment_Summary"]["B5"].value
        assert wb["Coded_Data"].max_row == 8
        # Must be real formulas (data_type "f"), not text that looks like one.
        bands = [wb["Coded_Data"].cell(row=r, column=4) for r in range(2, 9)]
        assert all(c.data_type == "f" for c in bands)
        assert bands[0].value.startswith("=IF(C2")
        ss = wb["Sentiment_Summary"]
        counts = [ss[f"{col}{r}"] for col in "BC" for r in range(5, 10)]
        counts += [ss[f"{col}{r}"] for col in "FG" for r in range(5, 8)]
        assert all(c.data_type == "f" for c in counts)
        evil = [c for c in wb["Raw_Data"]["C"] if str(c.value).startswith("=HYPERLINK")]
        assert evil and evil[0].data_type == "s"  # stored as text, not a formula
        assert "Engine_Trace" in wb.sheetnames

    sample = draw_sample(coded, n=5, seed=1)
    out_dir = settings.stage_dir("outputs", "t") / "validation"
    for coder in ("coder1", "coder2"):
        path = out_dir / f"coding_sheet_{coder}.xlsx"
        write_coding_sheet(sample, path)
        filled = pd.read_excel(path, sheet_name="Coding", dtype={"tweet_id": str})
        truth = coded.set_index("tweet_id").loc[filled["tweet_id"], FIELDS].reset_index(drop=True)
        filled[FIELDS] = truth
        if coder == "coder2":
            # one disagreement
            filled.loc[0, "sentiment_score"] = 1 if truth.loc[0, "sentiment_score"] != 1 else 5
        with pd.ExcelWriter(path, mode="a", if_sheet_exists="replace") as writer:
            filled.to_excel(writer, sheet_name="Coding", index=False)

    report = score_validation(
        coded, out_dir / "coding_sheet_coder1.xlsx", out_dir / "coding_sheet_coder2.xlsx",
        out_dir, adjudicated=None,
    ).read_text()  # fmt: skip
    assert "Tweets coded by both coders: **5**" in report
    assert "disagree on at least one field: **1**" in report
    assert (out_dir / "adjudication.xlsx").exists()


def test_keyword_search_results_are_in_scope_without_hashtags(tmp_path, monkeypatch, hashtags):
    monkeypatch.setenv("XETL_AUTHOR_HASH_SALT", "test-salt")
    s = Settings(data_dir=tmp_path / "data", config_dir=CONFIG, template_path=TEMPLATE)
    raw = s.stage_dir("raw", "kw")
    raw.mkdir(parents=True)
    base = {
        "timestamp": "2026-01-05T03:00:00+00:00", "hashtags": [], "lang": "in",
        "like_count": 0, "retweet_count": 0, "reply_count": 0, "quote_count": 0,
        "view_count": 0, "author_id_hash": "abc", "conversation_id": None,
        "in_reply_to_id": None, "retweeted_id": None, "quoted_id": None, "source": "x",
    }  # fmt: skip
    rows = [
        {**base, "tweet_id": "k1", "text": "Ramai Rohingya berniaga di Malaysia",
         "search_by": "keywords"},
        {**base, "tweet_id": "h1", "text": "Rohingya in Malaysia, no hashtag",
         "search_by": "hashtags"},
        {**base, "tweet_id": "i1", "search_by": "keywords",
         "text": "Pengungsi Rohingya di Aceh udah banyak banget, pemerintah harus bertindak"},
        {**base, "tweet_id": "i2", "search_by": "keywords",
         "text": "Pengungsi Rohingya kabur dari Malaysia, polisi bilang udah banyak banget"},
    ]  # fmt: skip
    (raw / "2026-01-05.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    hashtags = hashtags.model_copy(update={"keep_languages": ["ms", "en"]})
    tweets = run_transform(s, hashtags, "kw").set_index("tweet_id")
    assert tweets.at["k1", "in_scope"]  # found by keyword search
    assert not tweets.at["h1", "in_scope"]  # hashtag search record without a hashtag
    assert tweets.at["k1", "malaysia_context"]
    assert tweets.at["i1", "lang_detected"] == "id"
    assert not tweets.at["i1", "in_scope"]  # Indonesian, about Aceh: dropped
    assert tweets.at["i2", "in_scope"]  # Indonesian but mentions Malaysia: kept
