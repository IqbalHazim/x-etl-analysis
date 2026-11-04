"""Hashtag scope (config/hashtags.yaml): search query and per-tweet matching."""

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

HashtagMatch = Literal["primary", "variant", "typo", "split_pair", "additional", "none"]

HASHTAG_RE = re.compile(r"#(\w+)")
SPLIT_PAIR = ("Rohingya", "Malaysia")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Window(_Strict):
    since: date
    until: date  # exclusive

    @model_validator(mode="after")
    def check_order(self) -> "Window":
        if self.until <= self.since:
            raise ValueError("window.until must be after window.since")
        return self


class HashtagConfig(_Strict):
    # "hashtags": search the hashtags below. "keywords": search `keywords` instead;
    # the hashtags are then only used to label posts in the stats.
    search_by: Literal["hashtags", "keywords"] = "hashtags"
    keywords: list[str] = []
    primary: str
    variants: list[str] = []
    candidate_typos: list[str] = []
    additional: list[str] = []
    include_split_pair: bool = False
    require_malaysia_context: bool = False
    malaysia_context_terms: list[str] = []
    keep_languages: list[str] = []  # empty = keep all
    malay_markers: list[str] = []
    indonesian_markers: list[str] = []
    window: Window

    @model_validator(mode="after")
    def check_keywords(self) -> "HashtagConfig":
        if self.search_by == "keywords" and not self.keywords:
            raise ValueError("search_by is 'keywords' but the keywords list is empty")
        return self

    @property
    def tags(self) -> list[str]:
        return [self.primary, *self.variants, *self.candidate_typos, *self.additional]

    @property
    def context_re(self) -> re.Pattern | None:
        if not self.malaysia_context_terms:
            return None
        terms = sorted(self.malaysia_context_terms, key=len, reverse=True)  # longest first
        return re.compile(r"\b(?:" + "|".join(re.escape(t.lower()) for t in terms) + r")\b")


def load_hashtags(path: Path) -> HashtagConfig:
    with path.open(encoding="utf-8") as f:
        return HashtagConfig.model_validate(yaml.safe_load(f))


def build_query(config: HashtagConfig, since: date, until: date) -> str:
    """X search query for one window.

    Hashtag mode always includes the split pair (#Rohingya #Malaysia) and typos, so
    the pilot can count them; scope is decided later. Keyword mode ORs the entries,
    and words within one entry must all appear: ["rohingya malaysia"] finds posts
    containing both words.
    """
    window = f"since:{since.isoformat()} until:{until.isoformat()}"
    if config.search_by == "keywords":
        return f"({' OR '.join(f'({k})' for k in config.keywords)}) {window}"
    terms = [f"#{tag}" for tag in config.tags]
    terms.append("(" + " ".join(f"#{t}" for t in SPLIT_PAIR) + ")")
    return f"({' OR '.join(terms)}) {window}"


def tweet_hashtags(hashtags: list[str] | None, text: str) -> list[str]:
    """Hashtags as written, from the API field plus the text (the field can be empty)."""
    found = [h.lstrip("#") for h in (hashtags or [])]
    found += HASHTAG_RE.findall(text or "")
    return list(dict.fromkeys(found))  # dedupe, keep order


def classify(hashtags: list[str], config: HashtagConfig) -> HashtagMatch:
    """Which kind of configured hashtag a tweet carries. Case-insensitive."""
    lower = {h.lower() for h in hashtags}
    if config.primary.lower() in lower:
        return "primary"
    if lower & {v.lower() for v in config.variants}:
        return "variant"
    if lower & {t.lower() for t in config.candidate_typos}:
        return "typo"
    if {t.lower() for t in SPLIT_PAIR} <= lower:
        return "split_pair"
    if lower & {a.lower() for a in config.additional}:
        return "additional"
    return "none"


def in_scope(hashtags: list[str], config: HashtagConfig) -> bool:
    """Carries any configured hashtag (or the split pair, if enabled). Case-insensitive."""
    lower = {h.lower() for h in hashtags}
    if lower & {t.lower() for t in config.tags}:
        return True
    return config.include_split_pair and {t.lower() for t in SPLIT_PAIR} <= lower


def malaysia_context(text: str, hashtags: list[str], config: HashtagConfig) -> bool:
    """Mentions Malaysia in the text or hashtags, e.g. "rohingya di Selangor", #Malaysia.
    The Malaysia-specific hashtags (#RohingyaMalaysia and its variants) count too."""
    malaysian_tags = {t.lower() for t in [config.primary, *config.variants, *config.candidate_typos]}
    if {h.lower() for h in hashtags} & malaysian_tags:
        return True
    pattern = config.context_re
    return bool(pattern and pattern.search(f"{text} {' '.join(hashtags)}".lower()))
