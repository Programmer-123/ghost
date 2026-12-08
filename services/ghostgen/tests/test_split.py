"""Tests for the fixed TUNE / SCORE split of the pro clips (ghostgen v2). Owner: aryan."""

from __future__ import annotations

from ghostgen import split

# The 28 clips with usable swings under prodata's rule, and the TUNE half the hash gives them. Written down
# when split.py was first committed, before any v2 score on real data, so a change to the rule turns this red.
CLIPS = ("asal-farag-slowmo", "elshorbagy-farag-slowmo", "coll-hesham-slowmo", "farag-momen-worlds-2021",
         "fh-drive-slowmo-a", "fh-follow-through-lesson", "elsherbini-gohar-bo-2021", "topspin-fh-drive",
         "elwelily-elsherbini-slowmo", "asal-gaultier-toc-2020", "binns-fh-session", "sobhy-elsherbini-slowmo",
         "elhammamy-aitken", "pro-fh-slow-secret", "rob-slowmo-swing", "fh-drive-slowmo-b", "fh-drive-secret",
         "elias-coll-qatar-2021", "fh-drive-crosscourt", "farag-options-swings", "oncins-fh-drive",
         "elsherbini-elhammamy-2020", "elshorbagy-elias-toc-2019", "sobhy-elhammamy",
         "massaro-elsherbini-worlds-2013", "fh-elbow-training", "elshorbagy-strength", "farag-coll-bo-2019")
TUNE = CLIPS[:14]


def test_the_split_is_the_committed_one():
    got = split.halves(list(CLIPS))
    assert split.clips_in(got, split.TUNE) == list(TUNE)
    assert set(split.clips_in(got, split.SCORE)) == set(CLIPS[14:])


def test_the_split_ignores_order_and_repeats():
    a = split.halves(list(CLIPS))
    b = split.halves(list(reversed(CLIPS)) + list(CLIPS[:3]))
    assert a == b
    assert sum(h == split.TUNE for h in a.values()) == 14


def test_a_clip_is_one_unit_so_both_slots_share_a_half():
    # the split works on clip names; a match clip's two tracker slots are units of the same clip
    got = split.halves(list(CLIPS))
    for unit in ("farag-momen-worlds-2021-p1", "farag-momen-worlds-2021-p2"):
        assert got[unit.rsplit("-p", 1)[0]] == split.TUNE
