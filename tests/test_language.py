import pytest

from xetl.transform import malay_or_indonesian


@pytest.mark.parametrize(
    "text,guess,expected",
    [
        # Malaysian colloquial words outweigh lingua's guess
        ("aku tau la kau rohingya tapi jgn defend sgt", "id", "ms"),  # pilot-week miss
        ("rohingya datang lagi", "id", "id"),  # no markers: keep guess
        ("rohingya ni buka kedai kat selayang, tak bayar cukai", "id", "ms"),
        ("pendatang nak kerja je, polis kena ambil tindakan", "id", "ms"),
        # Indonesian colloquial words
        ("pengungsi rohingya di aceh udah banyak banget", "ms", "id"),
        ("kok bisa pemerintah diam aja", "ms", "id"),
        # English and undetermined are left alone
        ("rohingya refugees in malaysia", "en", "en"),
        ("rohingya", "und", "und"),
    ],
)
def test_markers_settle_malay_vs_indonesian(hashtags, text, guess, expected):
    assert malay_or_indonesian(text, guess, hashtags) == expected


def test_tie_keeps_lingua_guess(hashtags):
    # one marker each ("tak" vs "aja")
    assert malay_or_indonesian("tak tahu aja", "ms", hashtags) == "ms"
    assert malay_or_indonesian("tak tahu aja", "id", hashtags) == "id"
