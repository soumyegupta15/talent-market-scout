from talent_scout.analysis import hiring_outlook
from talent_scout.graph import clean, format_plan


def test_first_search_sends_no_what_or():
    text = format_plan({"what": "Software Engineer", "title_variants": ["Developer"]}, "Initial")
    assert "what_or: \n" in text


def test_empty_sample_is_not_favourable():
    label, reason = hiring_outlook(0, 0.0, 0.0)
    assert label != "Favourable"
    assert "Not enough data" in reason


def test_placeholder_words_are_not_searched():
    assert clean("Unspecified Software Engineer") == "Software Engineer"
    assert clean("Not specified") == ""
    assert clean("Senior") == "Senior"
