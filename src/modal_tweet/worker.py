from __future__ import annotations

from typing import Protocol, cast

import modal

from modal_tweet.schema import (
    ADAPTER_MODEL_ID,
    APP_NAME,
    BASE_MODEL_ID,
    GPU_TYPE,
    SCALEDOWN_WINDOW_SECONDS,
    VOLUME_NAME,
    TweetRequest,
    TweetResponse,
    sanitize_post,
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "pydantic>=2.11.0",
        "torch",
        "transformers>=4.52.0",
        "peft>=0.15.0",
        "accelerate>=1.6.0",
        "huggingface_hub>=0.30.0",
        "hf_transfer>=0.1.9",
        "sentencepiece",
    )
    .env(
        {
            "HF_HOME": "/cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        },
    )
)

with image.imports():  # pyright: ignore[reportUnknownMemberType]
    import torch  # pyright: ignore[reportMissingImports]
    from peft import (  # pyright: ignore[reportMissingImports]
        PeftModel,  # pyright: ignore[reportUnknownVariableType]
    )
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoProcessor,  # pyright: ignore[reportUnknownVariableType]
        DiffusionGemmaForBlockDiffusion,  # pyright: ignore[reportUnknownVariableType]
    )
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (  # pyright: ignore[reportMissingImports]
        EntropyBoundSamplerConfig,  # pyright: ignore[reportUnknownVariableType]
    )


class _TokenizerProto(Protocol):
    def apply_chat_template(  # noqa: PLR0913
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_tensors: str,
        return_dict: bool,
    ) -> _EncodedBatchProto: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


class _TensorProto(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


class _SequenceRowProto(Protocol):
    def tolist(self) -> list[int]: ...


class _SequencesProto(Protocol):
    def __getitem__(self, key: tuple[int, slice]) -> _SequenceRowProto: ...


class _GenerateOutProto(Protocol):
    @property
    def sequences(self) -> _SequencesProto: ...


class _EncodedBatchProto(Protocol):
    def to(self, device: object) -> _EncodedBatchProto: ...

    def __getitem__(self, key: str) -> _TensorProto: ...


class _BaseModelProto(Protocol):
    def generate(self, **kwargs: object) -> _GenerateOutProto: ...


class _PeftModelProto(Protocol):
    @property
    def device(self) -> object: ...

    def eval(self) -> object: ...

    def get_base_model(self) -> _BaseModelProto: ...


def _load_models(*, local_files_only: bool) -> tuple[_TokenizerProto, _PeftModelProto]:
    processor = AutoProcessor.from_pretrained(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        BASE_MODEL_ID,
        local_files_only=local_files_only,
    )
    tokenizer = cast("_TokenizerProto", processor.tokenizer)
    base_model = DiffusionGemmaForBlockDiffusion.from_pretrained(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,  # pyright: ignore[reportUnknownMemberType]
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    # Keep adapter attached via PEFT; merge_and_unload breaks tied encoder/decoder weights.
    peft_model = PeftModel.from_pretrained(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        base_model,
        ADAPTER_MODEL_ID,
        is_trainable=False,
        local_files_only=local_files_only,
    )
    model = cast("_PeftModelProto", peft_model)
    _ = model.eval()
    return tokenizer, model


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    scaledown_window=SCALEDOWN_WINDOW_SECONDS,
    timeout=600,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    volumes={"/cache": hf_cache},
)
class TweetModel:
    """Serverless A100-80GB worker for DiffusionGemma Tweet v5 with GPU snapshots."""

    tokenizer: _TokenizerProto
    model: _PeftModelProto

    @modal.enter(snap=True)  # pyright: ignore[reportUnknownMemberType]
    def load(self) -> None:
        """Load weights into GPU VRAM once and capture them in a Modal GPU snapshot."""
        torch.backends.cuda.matmul.allow_tf32 = True  # pyright: ignore[reportUnknownMemberType]
        torch.backends.cudnn.allow_tf32 = True  # pyright: ignore[reportUnknownMemberType]

        try:
            self.tokenizer, self.model = _load_models(local_files_only=True)
        except OSError:
            self.tokenizer, self.model = _load_models(local_files_only=False)
            hf_cache.commit()

    @modal.method()
    def generate(self, payload: dict[str, object]) -> dict[str, object]:
        """Generate a single X post from a validated TweetRequest payload."""
        request = TweetRequest.model_validate(payload)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.spark},
        ]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        input_ids = encoded["input_ids"]
        prompt_len = input_ids.shape[1]

        with torch.inference_mode():  # pyright: ignore[reportUnknownMemberType]
            output = self.model.get_base_model().generate(
                input_ids=input_ids,
                attention_mask=encoded["attention_mask"],
                max_new_tokens=request.max_new_tokens,
                max_denoising_steps=request.max_denoising_steps,
                t_min=0.4,
                t_max=0.8,
                sampler_config=EntropyBoundSamplerConfig(  # pyright: ignore[reportUnknownArgumentType]
                    entropy_bound=request.entropy_bound,
                ),
                stability_threshold=1,
                confidence_threshold=0.005,
                disable_compile=True,
                return_dict_in_generate=True,
            )

        generated_ids = output.sequences[0, prompt_len:].tolist()
        raw_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        response = TweetResponse(text=sanitize_post(raw_text))
        return response.model_dump()
