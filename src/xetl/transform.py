"""Transform: merge raw days, dedupe, clean text, classify posts, detect language."""

import json
import logging
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

from xetl.config import Settings
from xetl.hashtags import HashtagConfig, classify, in_scope, malaysia_context, tweet_hashtags
from xetl.text import clean_text, segments

log = logging.getLogger(__name__)

RAW_COLUMNS = [
    "tweet_id", "timestamp", "text", "hashtags", "lang", "like_count", "retweet_count",
    "reply_count", "quote_count", "view_count", "author_id_hash", "conversation_id",
    "in_reply_to_id", "retweeted_id", "quoted_id", "source", "search_by",
]  # fmt: skip
MIN_WORDS_FOR_LANGUAGE = 3


def post_type(row: pd.Series) -> str:
    if pd.notna(row["retweeted_id"]):
        return "retweet"
    if pd.notna(row["quoted_id"]):
        return "quote"
    if pd.notna(row["in_reply_to_id"]):
        return "reply"
    return "original"


def malay_or_indonesian(text: str, guess: str, config: HashtagConfig) -> str:
    """Settle ms vs id from words typical of each ("tak", "kat" vs "gak", "banget").

    lingua confuses the two on short, informal posts, so marker words decide when
    they disagree in number; otherwise lingua's guess stands.
    """
    if guess not in ("ms", "id"):
        return guess
    tokens = [t for clause in segments(text) for t in clause]
    malay = sum(t in config.malay_markers for t in tokens)
    indonesian = sum(t in config.indonesian_markers for t in tokens)
    if malay != indonesian:
        return "ms" if malay > indonesian else "id"
    return guess


def detect_languages(texts: pd.Series, config: HashtagConfig) -> pd.Series:
    """Our own language label next to X's `lang`, which often tags Malay as `in`."""
    # Swahili and Tagalog are included because X labels some of those posts "in"
    # too; without them lingua would have to call them Malay or Indonesian.
    detector = LanguageDetectorBuilder.from_languages(
        Language.MALAY, Language.ENGLISH, Language.INDONESIAN, Language.SWAHILI,
        Language.TAGALOG,
    ).build()  # fmt: skip

    def detect(text: str) -> str:
        words = [w for w in text.split() if not w.startswith(("#", "@", "<URL>"))]
        if len(words) < MIN_WORDS_FOR_LANGUAGE:
            return "und"
        language = detector.detect_language_of(" ".join(words))
        guess = language.iso_code_639_1.name.lower() if language else "und"
        return malay_or_indonesian(text, guess, config)

    return texts.map(detect)


def load_raw(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No extracted data in {raw_dir}. Run `xetl extract` first.")
    records = [json.loads(line) for f in files for line in f.open(encoding="utf-8")]
    return pd.DataFrame.from_records(records, columns=RAW_COLUMNS)


def run_transform(settings: Settings, config: HashtagConfig, run: str) -> pd.DataFrame:
    df = load_raw(settings.stage_dir("raw", run))
    collected = len(df)
    df = df.drop_duplicates("tweet_id").reset_index(drop=True)
    log.info("%d records, %d after removing duplicate IDs", collected, len(df))

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["text_clean"] = df["text"].fillna("").map(clean_text)
    df["hashtags"] = [tweet_hashtags(h, t) for h, t in zip(df["hashtags"], df["text"], strict=True)]
    df["hashtag_match"] = df["hashtags"].map(lambda tags: classify(tags, config))
    df["malaysia_context"] = [
        malaysia_context(t, h, config) for t, h in zip(df["text_clean"], df["hashtags"], strict=True)
    ]
    # Records written before these fields existed came from X hashtag searches.
    df["source"] = df["source"].astype("object").fillna("x")
    df["search_by"] = df["search_by"].astype("object").fillna("hashtags")
    # Hashtag-search posts are in scope by hashtag. Keyword-search posts already
    # matched a configured search, so the search itself defines the scope.
    df["in_scope"] = df["hashtags"].map(lambda tags: in_scope(tags, config)) | (
        df["search_by"] == "keywords"
    )
    if config.require_malaysia_context:
        df["in_scope"] &= df["malaysia_context"]
    df["post_type"] = df.apply(post_type, axis=1) if len(df) else pd.Series(dtype=str)
    df["lang_detected"] = detect_languages(df["text_clean"], config)
    # Posts in other languages (mostly Indonesian) are out of scope unless they
    # mention Malaysia, e.g. an Indonesian news post about refugees in Malaysia.
    df["excluded_language"] = (
        bool(config.keep_languages)
        & ~df["lang_detected"].isin(config.keep_languages)
        & ~df["malaysia_context"]
    )
    df["in_scope"] &= ~df["excluded_language"]
    # Same text posted many times (copy-paste campaigns) is flagged, not removed.
    key = df["text_clean"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df["duplicate_text_count"] = key.groupby(key).transform("size")

    out = settings.stage_dir("interim", run) / "tweets.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
