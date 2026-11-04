from datetime import date

import pytest

from xetl.hashtags import build_query, classify, in_scope, malaysia_context, tweet_hashtags


def test_query_covers_all_tags_and_window(hashtags):
    by_tag = hashtags.model_copy(update={"search_by": "hashtags", "additional": ["Rohingya"]})
    q = build_query(by_tag, date(2026, 1, 5), date(2026, 1, 6))
    assert "#RohingyaMalaysia OR #Rohingya_Malaysia" in q
    assert "OR #Rohingya OR" in q
    assert "(#Rohingya #Malaysia)" in q
    assert q.endswith("since:2026-01-05 until:2026-01-06")


def test_keyword_query_ors_entries_and_keeps_words_together(hashtags):
    by_kw = hashtags.model_copy(
        update={"search_by": "keywords", "keywords": ["rohingya malaysia", "rohingya lang:ms"]}
    )
    q = build_query(by_kw, date(2026, 1, 5), date(2026, 1, 6))
    assert q == (
        "((rohingya malaysia) OR (rohingya lang:ms)) since:2026-01-05 until:2026-01-06"
    )
    assert "#" not in q


def test_keyword_mode_needs_keywords(hashtags):
    data = hashtags.model_dump() | {"search_by": "keywords", "keywords": []}
    with pytest.raises(ValueError, match="keywords list is empty"):
        type(hashtags).model_validate(data)


@pytest.mark.parametrize(
    "tags,expected",
    [
        (["ROHINGYAMALAYSIA"], "primary"),
        (["rohingya_malaysia"], "variant"),
        (["RohingyaMalaysiaa"], "typo"),
        (["Rohingya", "malaysia"], "split_pair"),
        (["rohingya"], "additional"),
        (["Malaysia"], "none"),
    ],
)
def test_classify_is_case_insensitive(hashtags, tags, expected):
    assert classify(tags, hashtags) == expected


def test_additional_hashtag_is_in_scope(hashtags):
    assert in_scope(["ROHINGYA"], hashtags)
    assert in_scope(["RohingyaMalaysiaa"], hashtags)
    assert not in_scope(["Malaysia"], hashtags)


def test_split_pair_scope_follows_config(hashtags):
    narrow = hashtags.model_copy(update={"additional": []})
    assert not in_scope(["Rohingya", "Malaysia"], narrow)
    assert in_scope(["Rohingya", "Malaysia"], narrow.model_copy(update={"include_split_pair": True}))


@pytest.mark.parametrize(
    "text,tags,expected",
    [
        ("Ramai rohingya berniaga di Selangor", ["Rohingya"], True),
        ("Refugees in Kuala Lumpur", ["Rohingya"], True),
        ("Boat arrives in Aceh", ["Rohingya", "Malaysia"], True),
        ("kedai murah", ["RohingyaMalaysia"], True),
        ("Boat arrives in Aceh", ["Rohingya"], False),
        ("Cox's Bazar camp fire", ["Rohingya"], False),
        ("klinik dibuka", ["Rohingya"], False),  # "kl" only as a whole word
    ],
)
def test_malaysia_context(hashtags, text, tags, expected):
    assert malaysia_context(text, tags, hashtags) is expected


def test_hashtags_read_from_text_when_field_empty():
    assert tweet_hashtags([], "kedai bagus #RohingyaMalaysia") == ["RohingyaMalaysia"]
