from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, final, override

from modal_tweet.cli import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    AppNotDeployedError,
    AuthenticationRequiredError,
    LiveModalGateway,
    ModalCredentials,
    OnboardingError,
    load_modal_credentials,
    run_cli,
)
from modal_tweet.schema import TweetRequest, TweetResponse

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


@final
@dataclass
class FakeModalGateway:
    """In-memory Modal gateway for testing CLI onboarding and execution flows."""

    authenticated: bool = True
    deployed: bool = True
    expire_auth_once: bool = False
    always_reject_auth: bool = False
    fail_auth: bool = False
    reply: str = "shipped a zero-ops cli that wakes an A100 and sleeps to $0."
    events: list[str] = field(default_factory=list)
    requests: list[TweetRequest] = field(default_factory=list)

    def is_authenticated(self) -> bool:
        return self.authenticated

    def authenticate(self) -> None:
        self.events.append("authenticate")
        if self.fail_auth:
            msg = "Modal OAuth login did not complete."
            raise OnboardingError(msg)
        self.authenticated = True

    def deploy(self) -> None:
        self.events.append("deploy")
        self.deployed = True

    def generate(self, request: TweetRequest) -> TweetResponse:
        self.events.append("generate")
        self.requests.append(request)
        if self.always_reject_auth:
            msg = "still unauthorized"
            raise AuthenticationRequiredError(msg)
        if self.expire_auth_once:
            self.expire_auth_once = False
            msg = "expired token"
            raise AuthenticationRequiredError(msg)
        if not self.deployed:
            msg = "app missing"
            raise AppNotDeployedError(msg)
        return TweetResponse(text=self.reply)


class _TtyStringIO(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


def test_first_run_authenticates_deploys_and_prints_tweet() -> None:
    gateway = FakeModalGateway(authenticated=False, deployed=False)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["shipped", "a", "tiny", "modal", "cli"],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_OK
    assert gateway.events == ["authenticate", "generate", "deploy", "generate"]
    assert stdout.getvalue() == f"{gateway.reply}\n"
    assert "Modal OAuth" in stderr.getvalue()
    assert "Deploying serverless A100-80GB worker" in stderr.getvalue()


def test_warm_run_calls_generate_directly_without_reauth_or_redeploy() -> None:
    gateway = FakeModalGateway(authenticated=True, deployed=True)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["context dump here"],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_OK
    assert gateway.events == ["generate"]
    assert gateway.requests[0].spark == "Spark: context dump here"
    assert stdout.getvalue() == f"{gateway.reply}\n"
    assert stderr.getvalue() == ""


def test_expired_auth_triggers_reauth_and_retries() -> None:
    gateway = FakeModalGateway(authenticated=True, deployed=True, expire_auth_once=True)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["retry after token refresh"],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_OK
    assert gateway.events == ["generate", "authenticate", "generate"]
    assert stdout.getvalue() == f"{gateway.reply}\n"


def test_reads_context_from_piped_stdin() -> None:
    gateway = FakeModalGateway()
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        [],
        gateway=gateway,
        stdin=io.StringIO("piped rough note about serverless GPUs\n"),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_OK
    assert gateway.requests[0].spark == "Spark: piped rough note about serverless GPUs"
    assert stdout.getvalue() == f"{gateway.reply}\n"


def test_empty_context_returns_usage_exit_code_2() -> None:
    gateway = FakeModalGateway()
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        [],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_USAGE
    assert gateway.events == []
    assert stdout.getvalue() == ""
    assert "Usage: modal-tweet" in stderr.getvalue()


def test_repeated_auth_error_fails_instead_of_looping_oauth() -> None:
    gateway = FakeModalGateway(authenticated=False, always_reject_auth=True)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["some context"],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_ERROR
    assert gateway.events == ["authenticate", "generate"]
    assert "still rejected credentials" in stderr.getvalue()


def test_onboarding_failure_exits_nonzero_with_clean_stderr() -> None:
    gateway = FakeModalGateway(authenticated=False, fail_auth=True)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["some context"],
        gateway=gateway,
        stdin=_TtyStringIO(),
        stdout=stdout,
        stderr=stderr,
    )

    assert code == EXIT_ERROR
    assert stdout.getvalue() == ""
    assert "Modal OAuth login did not complete." in stderr.getvalue()


def test_live_gateway_detects_env_and_modal_toml_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    gateway = LiveModalGateway()
    assert gateway.is_authenticated() is False

    _ = (tmp_path / ".modal.toml").write_text(
        '[default]\ntoken_id = "ak-test"\ntoken_secret = "as-test"\n',
        encoding="utf-8",
    )
    assert gateway.is_authenticated() is True

    (tmp_path / ".modal.toml").unlink()
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-env")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-env")
    assert gateway.is_authenticated() is True


def test_load_modal_credentials_respects_active_and_requested_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("MODAL_PROFILE", raising=False)

    toml_file = tmp_path / ".modal.toml"
    _ = toml_file.write_text(
        '[work]\ntoken_id = "ak-work"\ntoken_secret = "as-work"\n\n'
        '[personal]\ntoken_id = "ak-personal"\ntoken_secret = "as-personal"\nactive = true\n',
        encoding="utf-8",
    )

    assert load_modal_credentials(toml_file) == ModalCredentials(
        token_id="ak-personal",
        token_secret="as-personal",
    )

    monkeypatch.setenv("MODAL_PROFILE", "work")
    assert load_modal_credentials(toml_file) == ModalCredentials(
        token_id="ak-work",
        token_secret="as-work",
    )
