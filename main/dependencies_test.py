"""Tests for how our dependencies resolve"""

import orjson


def test_orjson_is_meteorjson():
    """Without the alias, langsmith can drop traces while the app keeps working"""
    assert orjson.__name__ == "meteorjson"
