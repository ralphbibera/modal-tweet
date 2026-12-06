from __future__ import annotations

import pytest
from pydantic import ValidationError

from modal_tweet.schema import TweetRequest, TweetResponse, format_spark, sanitize_post


def test_format_spark_prefixes_plain_context_and_preserves_existing_prefix() -> None:
    assert format_spark("  shipped a serverless tweet cli  ") == (
        "Spark: shipped a serverless tweet cli"
    )
    assert format_spark("Spark: already prefixed") == "Spark: already prefixed"
    assert format_spark("spark: lowercase prefix") == "spark: lowercase prefix"


def test_format_spark_rejects_blank_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        _ = format_spark("   \n\t  ")


def test_sanitize_post_strips_closed_thought_channel_and_stop_tokens() -> None:
    raw = (
        "<|channel>thought\nLet's draft something punchy.<channel|>"
        "shipped a tiny cli that wakes an A100 on demand and sleeps to $0.<turn|>extra"
    )
    assert sanitize_post(raw) == (
        "shipped a tiny cli that wakes an A100 on demand and sleeps to $0."
    )


def test_sanitize_post_strips_unclosed_thought_channel() -> None:
    raw = "actual post before stray thought<|channel>thought\nunfinished reasoning"
    assert sanitize_post(raw) == "actual post before stray thought"


def test_sanitize_post_stops_at_eos_or_pad() -> None:
    assert sanitize_post("clean post<eos>trailing tokens") == "clean post"
    assert sanitize_post("clean post<pad><pad>") == "clean post"


def test_tweet_request_enforces_strict_boundary_contract() -> None:
    req = TweetRequest(spark="shipped v1")
    assert req.spark == "Spark: shipped v1"

    with pytest.raises(ValidationError):
        _ = TweetRequest.model_validate({"spark": "shipped v1", "unexpected": True})

    with pytest.raises(ValidationError):
        _ = TweetRequest(spark="shipped v1", max_denoising_steps=0)


def test_tweet_response_rejects_empty_text() -> None:
    resp = TweetResponse(text="  real post  ")
    assert resp.text == "real post"
    assert resp.char_count == len("real post")

    with pytest.raises(ValidationError):
        _ = TweetResponse(text="   ")
