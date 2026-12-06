from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Final, Protocol, TextIO, cast, final

import modal
from pydantic import ValidationError

from modal_tweet.schema import APP_NAME, CLASS_NAME, TweetRequest, TweetResponse

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_USAGE: Final[int] = 2


class AuthenticationRequiredError(RuntimeError):
    """Raised when Modal requires browser OAuth authentication."""


class AppNotDeployedError(RuntimeError):
    """Raised when the remote Modal app has not been deployed yet."""


class OnboardingError(RuntimeError):
    """Raised when automatic authentication or deployment fails."""


class ModalGateway(Protocol):
    """Boundary interface for Modal authentication, deployment, and remote inference."""

    def is_authenticated(self) -> bool:
        """Return True if local Modal credentials are already configured."""
        ...

    def authenticate(self) -> None:
        """Run interactive Modal OAuth login."""
        ...

    def deploy(self) -> None:
        """Deploy the serverless GPU worker to Modal."""
        ...

    def generate(self, request: TweetRequest) -> TweetResponse:
        """Invoke the remote TweetModel on Modal."""
        ...


class _RemoteGenerateMethod(Protocol):
    def remote(self, payload: dict[str, object]) -> dict[str, object]: ...


class _RemoteTweetModel(Protocol):
    generate: _RemoteGenerateMethod


class _RemoteTweetModelCls(Protocol):
    def __call__(self) -> _RemoteTweetModel: ...


@final
class LiveModalGateway:
    """Production Modal gateway backed by the local Modal CLI and Python SDK."""

    def __init__(self, worker_path: Path | None = None) -> None:
        """Initialize the gateway with the path to `worker.py`."""
        self._worker_path = worker_path or Path(__file__).with_name("worker.py")

    def is_authenticated(self) -> bool:
        """Check env vars or `~/.modal.toml` for existing Modal credentials."""
        if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
            return True
        config_path = Path.home() / ".modal.toml"
        if not config_path.is_file():
            return False
        content = config_path.read_text(encoding="utf-8")
        return "token_id" in content and "token_secret" in content

    def authenticate(self) -> None:
        """Launch `python -m modal setup` for interactive browser OAuth."""
        result = subprocess.run(
            [sys.executable, "-m", "modal", "setup"],
            check=False,
        )
        if result.returncode != 0:
            msg = "Modal OAuth login did not complete."
            raise OnboardingError(msg)

    def deploy(self) -> None:
        """Deploy `worker.py` to Modal using the active Python environment."""
        worker_file = self._worker_path.resolve(strict=True)
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "modal", "deploy", str(worker_file)],
            check=False,
        )
        if result.returncode != 0:
            msg = "Failed to deploy the Modal GPU worker."
            raise OnboardingError(msg)

    def generate(self, request: TweetRequest) -> TweetResponse:
        """Call the deployed Modal `TweetModel.generate` method."""
        try:
            raw_cls = cast(
                "_RemoteTweetModelCls",
                cast("object", modal.Cls.from_name(APP_NAME, CLASS_NAME)),
            )
            raw_response = raw_cls().generate.remote(request.model_dump())
        except modal.exception.AuthError as exc:
            msg = "Modal credentials are missing or expired."
            raise AuthenticationRequiredError(msg) from exc
        except modal.exception.NotFoundError as exc:
            msg = f"Modal app '{APP_NAME}' is not deployed."
            raise AppNotDeployedError(msg) from exc
        return TweetResponse.model_validate(raw_response)


def _write_line(stream: TextIO, text: str) -> None:
    _ = stream.write(f"{text}\n")
    stream.flush()


def execute_tweet(
    request: TweetRequest,
    gateway: ModalGateway,
    *,
    stderr: TextIO,
) -> TweetResponse:
    """Run generation, transparently authenticating and deploying on first use."""
    if not gateway.is_authenticated():
        _write_line(stderr, "No Modal login found. Opening browser for Modal OAuth...")
        gateway.authenticate()

    for _attempt in range(3):
        try:
            return gateway.generate(request)
        except AuthenticationRequiredError:
            _write_line(
                stderr,
                "Modal login expired or missing. Opening browser for Modal OAuth...",
            )
            gateway.authenticate()
        except AppNotDeployedError:
            _write_line(
                stderr,
                "First run detected. Deploying serverless A100-80GB worker to Modal "
                "(auto-sleeps to $0 when idle)...",
            )
            gateway.deploy()

    msg = "Unable to reach Modal worker after authentication and deployment."
    raise OnboardingError(msg)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modal-tweet",
        description=(
            "Turn a rough context dump into a human-sounding X post using "
            "DiffusionGemma Tweet v5 on serverless Modal GPUs."
        ),
    )
    _ = parser.add_argument(
        "context",
        nargs="*",
        help="Rough context dump for the post (or pipe via stdin).",
    )
    return parser


def _read_context(args_context: list[str], stdin: TextIO) -> str:
    joined = " ".join(args_context).strip()
    if joined:
        return joined
    if not stdin.isatty():
        return stdin.read().strip()
    return ""


def run_cli(
    argv: list[str] | None = None,
    *,
    gateway: ModalGateway | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse arguments, execute the tweet workflow, and return a POSIX exit code."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = _build_parser()
    parsed = parser.parse_args(argv)
    context_args = cast("list[str]", parsed.context)
    raw_context = _read_context(context_args, in_stream)

    if not raw_context:
        _write_line(err_stream, 'Usage: modal-tweet "context dump of the tweet you want"')
        return EXIT_USAGE

    try:
        request = TweetRequest(spark=raw_context)
    except ValidationError as exc:
        _write_line(err_stream, f"Invalid input: {exc}")
        return EXIT_USAGE

    active_gateway = gateway if gateway is not None else LiveModalGateway()
    try:
        response = execute_tweet(request, active_gateway, stderr=err_stream)
    except OnboardingError as exc:
        _write_line(err_stream, f"Error: {exc}")
        return EXIT_ERROR

    _write_line(out_stream, response.text)
    return EXIT_OK


def main() -> None:
    """Console script entry point."""
    raise SystemExit(run_cli())
