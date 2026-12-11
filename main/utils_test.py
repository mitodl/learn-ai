"""Utils tests"""

import datetime
from math import ceil

from main.utils import (
    anonymize_ident,
    chunks,
    is_near_now,
    now_in_utc,
)


def test_now_in_utc():
    """now_in_utc() should return the current time set to the UTC time zone"""
    now = now_in_utc()
    assert is_near_now(now)
    assert now.tzinfo == datetime.UTC


def test_is_near_now():
    """
    Test is_near_now for now
    """
    now = datetime.datetime.now(tz=datetime.UTC)
    assert is_near_now(now) is True
    later = now + datetime.timedelta(0, 6)
    assert is_near_now(later) is False
    earlier = now - datetime.timedelta(0, 6)
    assert is_near_now(earlier) is False


def test_chunks():
    """
    Test for chunks
    """
    input_list = list(range(113))
    output_list = []
    for nums in chunks(input_list):
        output_list += nums
    assert output_list == input_list

    output_list = []
    for nums in chunks(input_list, chunk_size=1):
        output_list += nums
    assert output_list == input_list

    output_list = []
    for nums in chunks(input_list, chunk_size=124):
        output_list += nums
    assert output_list == input_list


def test_chunks_iterable():
    """
    Test that chunks works on non-list iterables too
    """
    count = 113
    input_range = range(count)
    chunk_output = []
    for chunk in chunks(input_range, chunk_size=10):
        chunk_output.append(chunk)  # noqa: PERF402
    assert len(chunk_output) == ceil(113 / 10)

    range_list = []
    for chunk in chunk_output:
        range_list += chunk
    assert range_list == list(range(count))


def test_anonymize_ident_hides_raw_value():
    """The raw ident should not appear in the anonymized output."""
    session_key = "abc123def456"

    result = anonymize_ident(session_key)

    assert result.startswith("anon-")
    assert session_key not in result


def test_anonymize_ident_deterministic():
    """The same ident should always hash to the same value."""
    session_key = "abc123def456"

    assert anonymize_ident(session_key) == anonymize_ident(session_key)


def test_anonymize_ident_distinct_for_different_idents():
    """Different idents should hash to different values."""
    assert anonymize_ident("session_one") != anonymize_ident("session_two")


def test_anonymize_ident_keyed_by_secret(settings):
    """The hash should depend on SECRET_KEY, not just the ident."""
    session_key = "abc123def456"
    settings.SECRET_KEY = "first_secret_key"  # noqa: S105
    first = anonymize_ident(session_key)
    settings.SECRET_KEY = "second_secret_key"  # noqa: S105
    second = anonymize_ident(session_key)

    assert first != second
