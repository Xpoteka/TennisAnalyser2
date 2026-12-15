import re

import pytest

import cvat_labels as cl

LABELS = {1: "ball", 2: "player", **{10 + i: k for i, k in enumerate(cl.KEYPOINTS)}}


def test_skeleton_svg_has_every_keypoint_and_edge():
    svg = cl.skeleton_svg()
    names = re.findall(r'data-label-name="([^"]+)"', svg)
    assert names == cl.KEYPOINTS
    assert len(re.findall(r'data-type="edge"', svg)) == len(cl.EDGES)
    assert all(1 <= n <= 17 for edge in cl.EDGES for n in edge)


def test_task_specs_ball_range_and_pose_step():
    samples = {"clips": [
        {"file": "a.mp4", "ball_label_frames": [162, 661], "pose_label_frames": [0, 60, 120]},
        {"file": "b.mp4", "pose_label_frames": [0, 60]},
    ]}
    assert cl.task_specs(samples) == [
        {"name": "a ball", "file": "a.mp4", "start_frame": 162, "stop_frame": 661},
        {"name": "a pose", "file": "a.mp4", "start_frame": 0, "stop_frame": 120, "frame_filter": "step=60"},
        {"name": "b pose", "file": "b.mp4", "start_frame": 0, "stop_frame": 60, "frame_filter": "step=60"},
    ]


def test_task_specs_rejects_uneven_pose_frames():
    with pytest.raises(ValueError):
        cl.task_specs({"clips": [{"file": "a.mp4", "pose_label_frames": [0, 60, 100]}]})


def test_parse_task_name():
    assert cl.parse_task_name("2026-10-04_s01_A_0080_t231 ball") == ("2026-10-04_s01_A_0080_t231", "ball")
    assert cl.parse_task_name("clip pose") == ("clip", "pose")
    assert cl.parse_task_name("something else") is None


def test_ball_labels_maps_task_frames_to_video_frames():
    meta = {"start_frame": 162, "stop_frame": 661, "frame_filter": ""}
    shapes = [
        {"label_id": 1, "type": "points", "frame": 3, "points": [10.5, 20.0]},
        {"label_id": 1, "type": "points", "frame": 0, "points": [1.0, 2.0]},
    ]
    doc = cl.ball_labels("a", meta, shapes, LABELS)
    assert doc["frames"] == [162, 661]
    assert doc["balls"] == [{"frame": 162, "x": 1.0, "y": 2.0}, {"frame": 165, "x": 10.5, "y": 20.0}]


def test_ball_labels_keeps_first_of_duplicates_and_warns():
    meta = {"start_frame": 0, "stop_frame": 9, "frame_filter": ""}
    shapes = [
        {"label_id": 1, "type": "points", "frame": 2, "points": [1.0, 1.0]},
        {"label_id": 1, "type": "points", "frame": 2, "points": [5.0, 5.0]},
    ]
    warnings = []
    doc = cl.ball_labels("a", meta, shapes, LABELS, warn=warnings.append)
    assert doc["balls"] == [{"frame": 2, "x": 1.0, "y": 1.0}]
    assert len(warnings) == 1


def test_pose_labels_states_and_step():
    meta = {"start_frame": 0, "stop_frame": 120, "frame_filter": "step=60"}
    elements = [
        {"label_id": 10, "points": [5.0, 6.0], "occluded": False, "outside": False},
        {"label_id": 11, "points": [7.0, 8.0], "occluded": True, "outside": False},
        {"label_id": 12, "points": [9.0, 9.0], "occluded": False, "outside": True},
    ]
    shapes = [{"label_id": 2, "type": "skeleton", "frame": 2, "elements": elements}]
    doc = cl.pose_labels("a", meta, shapes, LABELS)
    assert doc["frames"] == [0, 60, 120]
    (player,) = doc["players"]
    assert player["frame"] == 120
    kps = player["keypoints"]
    assert kps[0] == [5.0, 6.0, "visible"]
    assert kps[1] == [7.0, 8.0, "occluded"]
    assert kps[2] == [None, None, "outside"]
    assert kps[3] == [None, None, "outside"]  # missing element: not labeled
    assert len(kps) == 17
