import importlib.util
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


spec = importlib.util.spec_from_file_location("camera_app", Path(__file__).with_name("uip1-1.py"))
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class CameraAppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        app.STATE_PATH = Path(self.directory.name) / "state.json"
        app.state = app.AppState()
        self.server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def request(self, path):
        try:
            response = urllib.request.urlopen(self.url + path, timeout=5)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.read()

    def api(self, query=""):
        status, body = self.request("/api?format=json&" + query)
        return status, json.loads(body)

    def test_existing_text_api_and_new_controls(self):
        status, body = self.request("/api?depth_delta=10&red=1.5")
        self.assertEqual(status, 200)
        self.assertIn(b"depth_ft=10\n", body)
        self.assertIn(b"red=1.50\n", body)
        _, state = self.api("mark_wt=1&toggle=reticle")
        self.assertEqual(state["water_table_ft"], 10)
        self.assertTrue(state["reticle"])
        self.assertIn(b"reticle=1\n", self.request("/api")[1])
        self.api("toggle=clahe")
        _, state = self.api("reset_enhancements=1")
        self.assertFalse(state["clahe"])
        self.assertTrue(state["reticle"])

    def test_presets_and_logs_survive_restart(self):
        self.api("red=1.5&toggle=clahe&depth_delta=10")
        self.assertEqual(self.api("save_preset=1")[0], 200)
        self.assertEqual(self.api("add_log=1&tag=Crack&note=Example")[0], 200)
        app.state = app.AppState()
        app.load_saved_state()
        _, state = self.api("load_preset=1")
        self.assertEqual(state["red"], 1.5)
        self.assertTrue(state["clahe"])
        self.assertEqual(state["logs"][0]["note"], "Example")
        self.assertEqual(state["logs"][0]["depth_ft"], 10)
        self.api("del_log=1")
        app.state = app.AppState()
        app.load_saved_state()
        self.assertEqual(app.state.logs, [])

    def test_bad_input_and_save_failure_do_not_change_state(self):
        self.assertEqual(self.api("depth_delta=10&red=nan")[0], 400)
        self.assertEqual(app.state.depth_ft, 0)
        with mock.patch.object(app, "save_state", side_effect=OSError("disk full")):
            status, body = self.api("depth_delta=10&add_log=1")
        self.assertEqual(status, 500)
        self.assertIn("save", body["error"])
        self.assertEqual(app.state.depth_ft, 0)
        self.assertEqual(app.state.logs, [])

    def test_auto_tune_and_image_processing(self):
        self.assertEqual(self.api("auto_tune=1")[0], 503)
        frame = np.full((48, 64, 3), (40, 80, 120), dtype=np.uint8)
        app.state.latest_raw = frame
        _, result = self.api("auto_tune=1")
        self.assertGreater(result["blue"], result["red"])
        self.assertEqual(app.enhance_frame(frame, True, True).shape, frame.shape)
        telemetry, gray = app.measure_telemetry(frame, None, 12.5)
        self.assertEqual(telemetry["fps"], 12.5)
        self.assertEqual(gray.shape, (120, 160))
        app.state.latest_proc = frame
        self.api("toggle=snap_osd")
        status, body = self.request("/snapshot")
        self.assertEqual(status, 200)
        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)


if __name__ == "__main__":
    unittest.main()
