import json
import subprocess
from unittest.mock import Mock

import pytest

from scripts.internal import check_eval_artifacts as artifacts


@pytest.fixture
def recorded_episode(tmp_path):
    cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    result = {"eval_time": 1, "success_rate": 1, "score": 100, "details": {"0": {"success": True, "score": 1}}}
    (tmp_path / "_result.json").write_text(json.dumps(result))
    (tmp_path / "episode_0000000.recordings.json").write_text(json.dumps(dict.fromkeys(cameras, 20)))
    return tmp_path, cameras


@pytest.mark.parametrize("decoded_frames", [20, 2])
def test_check_run_uses_writer_counts(recorded_episode, monkeypatch, decoded_frames):
    run_dir, cameras = recorded_episode
    probe = Mock(return_value=decoded_frames)
    monkeypatch.setattr(artifacts, "video_frames", probe)
    if decoded_frames == 20:
        assert artifacts.check_run(run_dir, 1, cameras)["eval_time"] == 1
        assert probe.call_count == len(cameras)
    else:
        with pytest.raises(ValueError, match="2 decoded frames, expected 20"):
            artifacts.check_run(run_dir, 1, cameras)


def test_probe_rejects_decoder_error_with_zero_exit_status(tmp_path, monkeypatch):
    probe = subprocess.CompletedProcess(args=[], returncode=0, stdout="20\n", stderr="Invalid NAL unit\n")
    monkeypatch.setattr(artifacts.subprocess, "run", Mock(return_value=probe))

    with pytest.raises(ValueError, match="Invalid NAL unit"):
        artifacts.video_frames(tmp_path / "clip.mp4")
