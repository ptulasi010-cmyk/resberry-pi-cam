# Borewell camera

The application targets a Raspberry Pi with a V4L2 USB camera. Install Python 3,
OpenCV and NumPy, then run:

```sh
python3 -m pip install -r requirements.txt
python3 uip1-1.py
```

On Raspberry Pi OS, system packages `python3-opencv` and `python3-numpy` may be
used instead of pip packages. Open `http://<pi-ip>:8080` for the controls or
`http://<pi-ip>:8080/view` for the viewer. The app binds to all network
interfaces and has no authentication; use it only on a trusted network.

The controls include optional CLAHE and sharpening, a reticle, snapshot
overlays, approximate image telemetry, gray-world auto-tuning, a saved color
preset and an inspection log. Auto-tuning requires a current, sufficiently
bright camera frame. Telemetry values are estimates, not calibrated
measurements. The preset and logs are stored in `borewell_state.json` beside
the script and survive restarts; current depth and the water-table mark do not.
Ensure the application can write to that directory. The state file is ignored
by Git.

On a Pi 3B+, optional enhancements may reduce frame rate; disable them if
performance is insufficient. Camera operation and performance require testing
on the actual device.

Run camera-independent tests with `python3 -m unittest test_uip1.py`.
