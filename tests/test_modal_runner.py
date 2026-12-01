from pathlib import Path
from queue import Empty
from unittest.mock import Mock

import pytest

modal = pytest.importorskip("modal")

import modal_runner as launcher  # noqa: E402


def test_policy_target_preserves_full_tls_endpoint():
    url = "wss://policy.example/ws/evaluate"
    assert launcher.policy_target_args("Pi_05", "", 0, url) == ["--policy-url", url]
    with pytest.raises(ValueError, match="cannot be combined"):
        launcher.policy_target_args("Pi_05", "", 9999, url)


def test_image_context_contains_client_runtime_without_policy_environments():
    ignored = modal.FilePatternMatcher.from_file(launcher.REPO_ROOT / ".dockerignore")
    for runtime_file in (
        "XPolicyLab/LICENSE",
        "XPolicyLab/client_server/ws/protocol/client.py",
        "XPolicyLab/policy/demo_policy/model.py",
        "XPolicyLab/policy/Pi_05/deploy.py",
        "XPolicyLab/policy/Pi_05/deploy.yml",
    ):
        assert not ignored(Path(runtime_file))
    for local_file in (
        "XPolicyLab/policy/Pi_05/model.py",
        "XPolicyLab/policy/Pi_05/local_config.yml",
        "XPolicyLab/policy/Pi_05/.venv/lib/site-packages/module.py",
        "XPolicyLab/policy/Pi_05/.env",
        "src/.env.local",
    ):
        assert ignored(Path(local_file))


def test_startup_deadline_cancels_unfinished_call(monkeypatch):
    monkeypatch.setattr(launcher, "STARTUP_TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(launcher.time, "monotonic", Mock(side_effect=[0, 0, 10]))
    startup_signal = Mock(spec=modal.Queue)
    startup_signal.get.side_effect = Empty
    call = Mock(spec=modal.FunctionCall)
    call.get.side_effect = TimeoutError

    with pytest.raises(TimeoutError, match="did not start within 10 seconds"):
        launcher.wait_for_client(call, startup_signal)

    call.get.assert_called_once_with(timeout=0)
    call.cancel.assert_called_once_with(terminate_containers=True)


def test_started_container_gets_separate_evaluation_budget(monkeypatch):
    monkeypatch.setattr(launcher, "EVAL_TIMEOUT_SECONDS", 20)
    startup_signal = Mock(spec=modal.Queue)
    startup_signal.get.return_value = True
    call = Mock(spec=modal.FunctionCall)
    call.get.return_value = {"returncode": 0}

    assert launcher.wait_for_client(call, startup_signal) == {"returncode": 0}
    call.get.assert_called_once_with(timeout=20)
    call.cancel.assert_not_called()


def test_remote_execution_timeout_is_reported_without_cancel():
    startup_signal = Mock(spec=modal.Queue)
    startup_signal.get.return_value = True
    call = Mock(spec=modal.FunctionCall)
    call.get.side_effect = modal.exception.FunctionTimeoutError("evaluation expired")

    with pytest.raises(modal.exception.FunctionTimeoutError, match="evaluation expired"):
        launcher.wait_for_client(call, startup_signal)

    call.cancel.assert_not_called()


def test_local_evaluation_deadline_cancels_unfinished_call():
    startup_signal = Mock(spec=modal.Queue)
    startup_signal.get.return_value = True
    call = Mock(spec=modal.FunctionCall)
    call.get.side_effect = TimeoutError

    with pytest.raises(TimeoutError):
        launcher.wait_for_client(call, startup_signal)

    call.cancel.assert_called_once_with(terminate_containers=True)
