from __future__ import annotations

import re
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

APP_NAME: Final[str] = "modal-tweet"
CLASS_NAME: Final[str] = "TweetModel"
VOLUME_NAME: Final[str] = "modal-tweet-hf-cache"
BASE_MODEL_ID: Final[str] = "google/diffusiongemma-26B-A4B-it"
ADAPTER_MODEL_ID: Final[str] = "micic-mihajlo/diffusiongemma-tweet-v5-lora"
GPU_TYPE: Final[str] = "A100-80GB"
SCALEDOWN_WINDOW_SECONDS: Final[int] = 90

DEFAULT_SYSTEM_PROMPT: Final[str] = (
    "Turn a rough note into an X post that sounds like a sharp human actually typing it. "
    "Cover the whole point in the note naturally without inventing facts, handles, or numbers. "
    "Keep the rhythm casual, direct, and unscripted. Output only the post."
)

_THOUGHT_CLOSED_RE: Final[re.Pattern[str]] = re.compile(
    r"<\|channel>thought\b.*?<channel\|>",
    flags=re.DOTALL,
)
_THOUGHT_OPEN_RE: Final[re.Pattern[str]] = re.compile(
    r"<\|channel>thought\b.*$",
    flags=re.DOTALL,
)
_STOP_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"(?:<turn\|>|<eos>|<pad>)")


def format_spark(raw_context: str) -> str:
    """Normalize user context into the `Spark:` prompt format expected by the LoRA."""
    cleaned = raw_context.strip()
    if not cleaned:
        msg = "Context cannot be empty."
        raise ValueError(msg)
    if cleaned.lower().startswith("spark:"):
        return cleaned
    return f"Spark: {cleaned}"


def sanitize_post(raw_output: str) -> str:
    """Strip Gemma thought channels and trailing control tokens from raw model output."""
    without_closed = _THOUGHT_CLOSED_RE.sub("", raw_output)
    without_open = _THOUGHT_OPEN_RE.sub("", without_closed)
    return _STOP_TOKEN_RE.split(without_open, maxsplit=1)[0].strip()


class TweetRequest(BaseModel):
    """Validated generation request sent from the CLI to the Modal GPU worker."""

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, frozen=True, extra="forbid")

    spark: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_new_tokens: int = Field(default=256, ge=16, le=512)
    max_denoising_steps: int = Field(default=48, ge=1, le=128)
    entropy_bound: float = Field(default=0.1, gt=0.0, le=1.0)

    @field_validator("spark")
    @classmethod
    def _validate_spark(cls, value: str) -> str:
        return format_spark(value)

    @field_validator("system_prompt")
    @classmethod
    def _validate_system_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "System prompt cannot be empty."
            raise ValueError(msg)
        return cleaned


class TweetResponse(BaseModel):
    """Validated post returned by the Modal GPU worker."""

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, frozen=True, extra="forbid")

    text: str

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "Model returned an empty post."
            raise ValueError(msg)
        return cleaned

    @property
    def char_count(self) -> int:
        """Character length of the generated post."""
        return len(self.text)
