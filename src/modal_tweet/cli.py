from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, TextIO, cast, final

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


@final
@dataclass(frozen=True, slots=True)
class ModalCredentials:
    """Explicit Modal API credentials loaded from environment or `~/.modal.toml`."""

    token_id: str
    token_secret: str


def _select_profile(
    profiles: dict[str, dict[str, object]],
    requested_profile: str,
) -> dict[str, object] | None:
    if requested_profile:
        return profiles.get(requested_profile)
    for section in profiles.values():
        if section.get("active") is True:
            return section
    if len(profiles) == 1:
        return next(iter(profiles.values()))
    return None


def _extract_credentials(section: dict[str, object] | None) -> ModalCredentials | None:
    if section is None:
        return None
    token_id = section.get("token_id")
    token_secret = section.get("token_secret")
    if (
        isinstance(token_id, str)
        and isinstance(token_secret, str)
        and token_id.strip()
        and token_secret.strip()
    ):
        return ModalCredentials(token_id=token_id.strip(), token_secret=token_secret.strip())
    return None


def load_modal_credentials(config_path: Path | None = None) -> ModalCredentials | None:
    """Load Modal credentials deterministically from env vars or `~/.modal.toml`."""
    env_id = os.environ.get("MODAL_TOKEN_ID", "").strip()
    env_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if env_id and env_secret:
        return ModalCredentials(token_id=env_id, token_secret=env_secret)

    toml_path = config_path if config_path is not None else Path.home() / ".modal.toml"
    if not toml_path.is_file():
        return None

    try:
        raw_data = cast("dict[str, object]", tomllib.loads(toml_path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError):
        return None

    profiles = {
        name: cast("dict[str, object]", section)
        for name, section in raw_data.items()
        if isinstance(section, dict)
    }
    selected = _select_profile(profiles, os.environ.get("MODAL_PROFILE", "").strip())
    return _extract_credentials(selected)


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
    """Production Modal gateway backed by explicit per-call credentials."""

    def __init__(
        self,
        worker_path: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        """Initialize the gateway with explicit paths to `worker.py` and `.modal.toml`."""
        self._worker_path = worker_path or Path(__file__).with_name("worker.py")
        self._config_path = config_path

    def is_authenticated(self) -> bool:
        """Return True when valid Modal credentials exist in env or `~/.modal.toml`."""
        return load_modal_credentials(self._config_path) is not None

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
        """Call the deployed Modal `TweetModel.generate` method with explicit credentials."""
        creds = load_modal_credentials(self._config_path)
        if creds is None:
            msg = "Modal credentials are missing."
            raise AuthenticationRequiredError(msg)

        import modal  # noqa: PLC0415

        try:
            client = modal.Client.from_credentials(creds.token_id, creds.token_secret)
            raw_cls = cast(
                "_RemoteTweetModelCls",
                cast("object", modal.Cls.from_name(APP_NAME, CLASS_NAME, client=client)),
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


def _generate_with_deploy_recovery(
    request: TweetRequest,
    gateway: ModalGateway,
    *,
    stderr: TextIO,
) -> TweetResponse:
    try:
        return gateway.generate(request)
    except AppNotDeployedError:
        _write_line(
            stderr,
            "First run detected. Deploying serverless A100-80GB worker to Modal "
            "(auto-sleeps to $0 when idle)...",
        )
        gateway.deploy()
        try:
            return gateway.generate(request)
        except AppNotDeployedError as exc:
            msg = "Modal worker remained unreachable after deployment."
            raise OnboardingError(msg) from exc


def execute_tweet(
    request: TweetRequest,
    gateway: ModalGateway,
    *,
    stderr: TextIO,
) -> TweetResponse:
    """Run generation with deterministic single-pass OAuth and deploy onboarding."""
    authenticated_now = False
    if not gateway.is_authenticated():
        _write_line(stderr, "No Modal login found. Opening browser for Modal OAuth...")
        gateway.authenticate()
        authenticated_now = True

    try:
        return _generate_with_deploy_recovery(request, gateway, stderr=stderr)
    except AuthenticationRequiredError as exc:
        if authenticated_now:
            msg = "Modal still rejected credentials after OAuth login."
            raise OnboardingError(msg) from exc
        _write_line(
            stderr,
            "Modal login expired or missing. Opening browser for Modal OAuth...",
        )
        gateway.authenticate()
        try:
            return _generate_with_deploy_recovery(request, gateway, stderr=stderr)
        except AuthenticationRequiredError as retry_exc:
            msg = "Modal still rejected credentials after OAuth login."
            raise OnboardingError(msg) from retry_exc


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
