import threading

import numpy as np
import zmq

from forgis import groot_client as g


def fake_server(socket, seen):
    for _ in range(2):
        request = g.unpack(socket.recv())
        seen.append(request)
        if request["endpoint"] == "ping":
            socket.send(g.pack({"status": "ok"}))
            continue
        state = request["data"]["observation"]["state"]["single_arm"]
        arm = np.repeat(state, 16, axis=1) + np.arange(16, dtype=np.float32)[None, :, None] * 0.01
        grips = np.full((1, 16, 1), 0.75, np.float32)
        grips[0, 0, 0] = 0.0  # step 0 (already past by the time the answer is back) differs
        socket.send(g.pack([{"single_arm": arm, "gripper": grips}, {}]))


def test_round_trip():
    socket = zmq.Context.instance().socket(zmq.REP)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    seen = []
    thread = threading.Thread(target=fake_server, args=(socket, seen), daemon=True)
    thread.start()
    policy = g.GrootPolicy("127.0.0.1", port, timeout_ms=3000, open_m=0.140, closed_m=0.0)
    image = np.zeros((48, 64, 3), np.uint8)
    image[..., 0] = 255  # blue in BGR
    obs = {"at": __import__("time").monotonic() - 0.2, "position": np.arange(6) * 0.1, "gripper": 0.2, "images": {"cam1": image, "cam2": image}}
    assert policy.ping()
    targets, width = policy(obs, "approach and inspect the terminal block")
    thread.join(2)
    sent = seen[1]["data"]["observation"]
    assert sent["video"]["front"].shape == (1, 1, 48, 64, 3) and sent["video"]["front"][0, 0, 0, 0, 2] == 255  # RGB
    assert sent["state"]["single_arm"].dtype == np.float32 and sent["state"]["gripper"].shape == (1, 1, 1)
    assert sent["language"][g.LANGUAGE_KEY] == [["approach and inspect the terminal block"]]
    assert isinstance(targets, list) and np.shape(targets) == (16, 6)
    assert np.allclose(targets[0], obs["position"], atol=1e-6)
    assert abs(width - 0.035) < 1e-6
    socket.close(linger=0)


def test_gripper_width_scaled():
    assert abs(g.gripper_state({"gripper_width": 0.035}, 0.140, 0.0) - 0.75) < 1e-6
    assert g.gripper_state({"gripper": 0.3, "gripper_width": 0.0}, 0.140, 0.0) == 0.3
    assert g.gripper_state({"gripper_width": None}, 0.140, 0.0) == 0.0


def test_jpeg_video_round_trip():
    image = np.zeros((48, 64, 3), np.uint8)
    image[..., 0] = 255  # blue in BGR
    obs = {"position": np.zeros(6), "gripper": 0.0, "images": {"cam1": image, "cam2": image}}
    sent = g.unpack(g.pack(g.observation(obs, "task", jpeg_quality=90)))
    assert isinstance(sent["video"]["front"], bytes) and len(sent["video"]["front"]) < image.nbytes
    video = g.decode_video(sent)["video"]
    assert video["wrist"].shape == (1, 1, 48, 64, 3) and video["wrist"].dtype == np.uint8
    assert video["front"][0, 0, 10, 10, 2] > 240 and video["front"][0, 0, 10, 10, 0] < 15  # still RGB
