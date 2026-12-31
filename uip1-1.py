#!/usr/bin/env python3
import glob
import math
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

# Stream settings
BUILD = "2026-12-31"
HOST = "0.0.0.0"
PORT = 8080
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS_TARGET = 20
STREAM_JPEG_Q = 70
SNAP_JPEG_Q = 95

# Hardware defaults (MS2109)
HW_BRIGHTNESS = -20
HW_CONTRAST = 140


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "color"  # "color" or "gray"
        self.depth_ft = 0
        self.red = 1.00
        self.green = 1.00
        self.blue = 1.00
        self.sat = 0.80
        self.hue = 0
        # Client GPU CSS filter state (synced across all devices)
        self.exp = 100
        self.con = 100
        self.csat = 100
        self.chue = 0
        self.sep = 0
        self.yb = 0
        self.wb = 100
        self.css_filter = "brightness(100%) contrast(100%) saturate(100%) hue-rotate(0deg) sepia(0%)"
        # Encode stream once per frame; snapshot + raw encoded on demand
        self.latest_jpg = None    # processed, q70  -> streamed
        self.latest_raw = None    # unprocessed BGR -> /rawsnap for Auto WB
        self.latest_proc = None   # processed BGR   -> /snapshot on demand


state = AppState()


def js_round(x):
    """Round half up, like JavaScript Math.round, so the server CSS filter
    matches the one the control page builds locally."""
    return int(math.floor(x + 0.5))


def compute_css_filter():
    eff_b = js_round(state.exp * (state.wb / 100.0))
    eff_sep = max(0, min(100, state.sep + (js_round(state.yb * 0.6) if state.yb > 0 else 0)))
    eff_hue = state.chue + (js_round(state.yb * 0.45) if state.yb < 0 else 0)
    return (
        f"brightness({eff_b}%) contrast({state.con}%) "
        f"saturate({state.csat}%) hue-rotate({eff_hue}deg) sepia({eff_sep}%)"
    )


def find_cam():
    for d in sorted(glob.glob("/dev/video*")):
        cap = cv2.VideoCapture(d, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                print(f"[CAM] Using {d}", flush=True)
                return d
    print("[CAM] Fallback to /dev/video1", flush=True)
    return "/dev/video1"


def apply_color(frame, red, green, blue, sat, hue, mode):
    if mode == "gray":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    # Apply BGR channel gains
    if red != 1.0 or green != 1.0 or blue != 1.0:
        b, g, r = cv2.split(frame)
        b = cv2.multiply(b, blue)
        g = cv2.multiply(g, green)
        r = cv2.multiply(r, red)
        frame = cv2.merge((b, g, r))

    # Apply HSV saturation and hue shift if needed
    if sat != 1.0 or hue != 0:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int16)
        if hue != 0:
            hsv[:, :, 0] = (hsv[:, :, 0] + int(hue / 2)) % 180
        if sat != 1.0:
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return frame


def capture_loop():
    dev = find_cam()
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, HW_BRIGHTNESS)
    cap.set(cv2.CAP_PROP_CONTRAST, HW_CONTRAST)

    interval = 1.0 / FPS_TARGET
    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.5)
            cap.release()
            dev = find_cam()
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
            cap.set(cv2.CAP_PROP_BRIGHTNESS, HW_BRIGHTNESS)
            cap.set(cv2.CAP_PROP_CONTRAST, HW_CONTRAST)
            continue

        with state.lock:
            r, g, b = state.red, state.green, state.blue
            s, h, m = state.sat, state.hue, state.mode

        out = apply_color(frame, r, g, b, s, h, m)

        ok1, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_Q])
        if ok1:
            with state.lock:
                state.latest_jpg = jpg.tobytes()
                state.latest_raw = frame.copy()
                state.latest_proc = out.copy()

        dt = time.time() - t0
        if dt < interval:
            time.sleep(interval - dt)


VIEW_HTML = rb"""<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Borewell Live View</title>
<style>
  body { margin:0; background:#000; color:#fff; font-family:sans-serif; text-align:center; }
  img { width:100%; max-height:100vh; object-fit:contain; display:block; margin:0 auto; }
  #hud { position:fixed; top:10px; left:10px; background:rgba(0,0,0,0.65); padding:6px 12px; border-radius:6px; font-size:18px; font-weight:bold; color:#facc15; z-index:10; }
</style>
</head>
<body>
<div id="hud">Depth: <span id="d">0</span> ft</div>
<img id="v" src="/stream.mjpg">
<script>
setInterval(function(){
  fetch('/api').then(function(r){ return r.text(); }).then(function(t){
    var cm = t.match(/^css=(.*)$/m);
    if (cm) {
      var img = document.getElementById('v');
      if (img && img.style.filter !== cm[1]) img.style.filter = cm[1];
    }
    var dm = t.match(/^depth_ft=(-?\d+)/m);
    if (dm) document.getElementById('d').innerText = dm[1];
  }).catch(function(){});
}, 800);
</script>
</body>
</html>"""


INDEX_HTML = rb"""<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Borewell Camera Control</title>
<style>
  body { margin:0; padding:10px; background:#0f172a; color:#f8fafc; font-family:sans-serif; }
  .wrap { max-width:720px; margin:0 auto; }
  .vidbox { position:relative; background:#000; border-radius:8px; overflow:hidden; margin-bottom:10px; }
  img { width:100%; display:block; }
  #hud { position:absolute; top:8px; left:8px; background:rgba(0,0,0,0.65); padding:4px 10px; border-radius:6px; font-size:16px; font-weight:bold; color:#facc15; }
  .grid { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-bottom:10px; }
  button { padding:10px; border:0; border-radius:6px; font-weight:bold; font-size:14px; cursor:pointer; color:#fff; background:#334155; }
  .g { background:#10b981; color:#000; }
  .b { background:#0ea5e9; }
  .y { background:#eab308; color:#000; }
  .w { background:#e2e8f0; color:#0f172a; }
  .full { width:100%; margin-top:6px; }
  .card { background:#1e293b; padding:10px; border-radius:8px; margin-top:8px; }
  label { display:block; font-size:13px; margin-top:6px; }
  input[type=range] { width:100%; }
  .title { font-weight:bold; color:#38bdf8; margin-bottom:4px; }
  .note { font-size:12px; color:#94a3b8; margin-top:8px; text-align:center; }
</style>
</head>
<body>
<div class="wrap">
  <div class="vidbox">
    <div id="hud">Depth: <span id="depth-val">0</span> ft</div>
    <img id="v" src="/stream.mjpg">
  </div>

  <div class="grid">
    <button onclick="sendDepth(-10)">-10 ft</button>
    <button class="g" onclick="sendDepth(10)">+10 ft</button>
    <button onclick="resetDepth()">Reset 0 ft</button>
    <button onclick="toggleMode()">Gray / Color</button>
    <button class="b" onclick="window.location.href='/snapshot'">Snapshot</button>
    <button class="y" onclick="balanceYellow()">Balance Yellow</button>
  </div>

  <div class="card">
    <div class="title">Pi Camera Matrix &amp; HSV (Synced)</div>
    <label>Red Ratio: <span id="red-val">1.00</span></label>
    <input type="range" id="red" min="0" max="2" step="0.01" value="1.00" oninput="onSlider()">
    <label>Green Ratio: <span id="green-val">1.00</span></label>
    <input type="range" id="green" min="0" max="2" step="0.01" value="1.00" oninput="onSlider()">
    <label>Blue Ratio: <span id="blue-val">1.00</span></label>
    <input type="range" id="blue" min="0" max="4" step="0.01" value="1.00" oninput="onSlider()">
    <label>Saturation: <span id="sat-val">0.80</span></label>
    <input type="range" id="sat" min="0" max="2" step="0.01" value="0.80" oninput="onSlider()">
    <label>Hue: <span id="hue-val">0</span></label>
    <input type="range" id="hue" min="-180" max="180" step="1" value="0" oninput="onSlider()">
  </div>

  <div class="card">
    <div class="title">Live GPU Color Grade (Synced to All Devices)</div>
    <label>Brightness: <span id="ev">100%</span></label>
    <input type="range" id="ex" min="40" max="180" value="100" oninput="onSlider()">
    <label>Contrast: <span id="cv">100%</span></label>
    <input type="range" id="cn" min="50" max="200" value="100" oninput="onSlider()">
    <label>CSS Saturation: <span id="sv">100%</span></label>
    <input type="range" id="cs" min="0" max="200" value="100" oninput="onSlider()">
    <label>CSS Hue: <span id="hv">0</span></label>
    <input type="range" id="ch" min="-180" max="180" value="0" oninput="onSlider()">
    <label>Warmth (Sepia): <span id="wv">0%</span></label>
    <input type="range" id="sp" min="0" max="100" value="0" oninput="onSlider()">
    <label>Yellow Balance (Cool to Warm): <span id="ybv">0</span></label>
    <input type="range" id="yb" min="-100" max="100" value="0" oninput="onSlider()">
    <label>White Balance (Level): <span id="wbv">100%</span></label>
    <input type="range" id="wb" min="50" max="160" value="100" oninput="onSlider()">

    <button class="full" onclick="resetAllColor()">Reset All Color</button>
    <button class="full y" onclick="setYB()">Yellow Preset (Saved)</button>
    <button class="full w" onclick="autoWB()">Auto White Balance</button>
  </div>

  <div class="note">Client clean link (no sliders): <b>/view</b></div>
</div>

<script>
var _pushing = false;
var _pushTimer = null;
var _dragging = false;

Array.prototype.forEach.call(document.querySelectorAll('input[type=range]'), function(el){
  el.addEventListener('pointerdown', function(){ _dragging = true; });
});
window.addEventListener('pointerup', function(){ _dragging = false; });
window.addEventListener('pointercancel', function(){ _dragging = false; });

function setLabels(){
  document.getElementById('red-val').innerText = Number(red.value).toFixed(2);
  document.getElementById('green-val').innerText = Number(green.value).toFixed(2);
  document.getElementById('blue-val').innerText = Number(blue.value).toFixed(2);
  document.getElementById('sat-val').innerText = Number(sat.value).toFixed(2);
  document.getElementById('hue-val').innerText = hue.value;
  document.getElementById('ev').innerText = ex.value + '%';
  document.getElementById('cv').innerText = cn.value + '%';
  document.getElementById('sv').innerText = cs.value + '%';
  document.getElementById('hv').innerText = ch.value;
  document.getElementById('wv').innerText = sp.value + '%';
  document.getElementById('ybv').innerText = yb.value;
  document.getElementById('wbv').innerText = wb.value + '%';
}

function applyLocalCSS(){
  var effB = Math.round(Number(ex.value) * (Number(wb.value) / 100));
  var y = Number(yb.value);
  var effSep = Math.max(0, Math.min(100, Number(sp.value) + (y > 0 ? Math.round(y * 0.6) : 0)));
  var effHue = Number(ch.value) + (y < 0 ? Math.round(y * 0.45) : 0);
  var fStr = 'brightness(' + effB + '%) contrast(' + cn.value + '%) saturate(' + cs.value + '%) hue-rotate(' + effHue + 'deg) sepia(' + effSep + '%)';
  v.style.filter = fStr;
  return fStr;
}

function pushState(){
  var q = '/api?red=' + red.value +
    '&green=' + green.value +
    '&blue=' + blue.value +
    '&sat=' + sat.value +
    '&hue=' + hue.value +
    '&exp=' + ex.value +
    '&con=' + cn.value +
    '&csat=' + cs.value +
    '&chue=' + ch.value +
    '&sep=' + sp.value +
    '&yb=' + yb.value +
    '&wb=' + wb.value;
  _pushing = true;
  fetch(q).catch(function(){}).finally(function(){
    setTimeout(function(){ _pushing = false; }, 150);
  });
}

function onSlider(){
  setLabels();
  applyLocalCSS();
  _pushing = true;
  clearTimeout(_pushTimer);
  _pushTimer = setTimeout(pushState, 60);
}

function sendDepth(d){
  fetch('/api?depth_delta=' + d).then(syncNow).catch(function(){});
}
function resetDepth(){
  fetch('/api?depth_reset=1').then(syncNow).catch(function(){});
}
function toggleMode(){
  fetch('/api?toggle_mode=1').then(syncNow).catch(function(){});
}
function balanceYellow(){
  red.value = '0.64'; green.value = '0.88'; blue.value = '2.60'; sat.value = '0.80'; hue.value = '0';
  onSlider();
}
function setYB(){
  red.value = '1.00';
  green.value = '0.81'; blue.value = '1.00'; sat.value = '1.00'; hue.value = '1';
  ex.value = '126'; cn.value = '78'; cs.value = '67'; ch.value = '0'; sp.value = '23';
  yb.value = '0'; wb.value = '100';
  onSlider();
}
function resetAllColor(){
  red.value = '1.00'; green.value = '1.00'; blue.value = '1.00'; sat.value = '1.00'; hue.value = '0';
  ex.value = '100'; cn.value = '100'; cs.value = '100'; ch.value = '0'; sp.value = '0'; yb.value = '0'; wb.value = '100';
  onSlider();
}
function autoWB(){
  var im = new Image();
  im.crossOrigin = 'anonymous';
  im.onload = function(){
    var c = document.createElement('canvas');
    c.width = 64; c.height = 48;
    var x = c.getContext('2d');
    x.drawImage(im, 0, 0, 64, 48);
    var d = x.getImageData(21, 16, 22, 16).data;
    var r=0, g=0, b=0, n=0;
    for (var i=0; i<d.length; i+=4){ r+=d[i]; g+=d[i+1]; b+=d[i+2]; n++; }
    r/=n; g/=n; b/=n;
    var m = (r+g+b)/3;
    red.value = Math.min(2, Math.max(0.2, m/Math.max(1,r))).toFixed(2);
    green.value = Math.min(2, Math.max(0.2, m/Math.max(1,g))).toFixed(2);
    blue.value = Math.min(4, Math.max(0.2, m/Math.max(1,b))).toFixed(2);
    onSlider();
  };
  im.src = '/rawsnap?t=' + Date.now();
}

function syncNow(){
  if (_pushing || _dragging) return;
  fetch('/api').then(function(r){ return r.text(); }).then(function(t){
    if (_pushing || _dragging) return;
    var lines = t.trim().split('\n');
    var map = {};
    for (var i=0; i<lines.length; i++){
      var idx = lines[i].indexOf('=');
      if (idx > 0) map[lines[i].slice(0, idx)] = lines[i].slice(idx + 1);
    }
    if (map.depth_ft !== undefined) document.getElementById('depth-val').innerText = map.depth_ft;
    if (map.red !== undefined) red.value = map.red;
    if (map.green !== undefined) green.value = map.green;
    if (map.blue !== undefined) blue.value = map.blue;
    if (map.sat !== undefined) sat.value = map.sat;
    if (map.hue !== undefined) hue.value = map.hue;
    if (map.exp !== undefined) ex.value = map.exp;
    if (map.con !== undefined) cn.value = map.con;
    if (map.csat !== undefined) cs.value = map.csat;
    if (map.chue !== undefined) ch.value = map.chue;
    if (map.sep !== undefined) sp.value = map.sep;
    if (map.yb !== undefined) yb.value = map.yb;
    if (map.wb !== undefined) wb.value = map.wb;
    setLabels();
    if (map.css !== undefined && v.style.filter !== map.css) v.style.filter = map.css;
  }).catch(function(){});
}

setInterval(syncNow, 800);
syncNow();
</script>
</body>
</html>"""


API_INT_PARAMS = ("hue", "exp", "con", "csat", "chue", "sep", "yb", "wb", "depth_delta")
API_FLOAT_PARAMS = ("red", "green", "blue", "sat")


def validate_params(params):
    for key in API_INT_PARAMS:
        if key in params:
            int(params[key][0])
    for key in API_FLOAT_PARAMS:
        if key in params:
            float(params[key][0])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query)

        if path == "/view":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(VIEW_HTML)
            return

        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(INDEX_HTML)
            return

        if path == "/api":
            try:
                validate_params(params)
            except ValueError:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b"error=bad_param\n")
                return
            with state.lock:
                if "depth_delta" in params:
                    state.depth_ft = max(0, state.depth_ft + int(params["depth_delta"][0]))
                if "depth_reset" in params:
                    state.depth_ft = 0
                if "toggle_mode" in params:
                    state.mode = "gray" if state.mode == "color" else "color"
                if "red" in params:
                    state.red = float(params["red"][0])
                if "green" in params:
                    state.green = float(params["green"][0])
                if "blue" in params:
                    state.blue = float(params["blue"][0])
                if "sat" in params:
                    state.sat = float(params["sat"][0])
                if "hue" in params:
                    state.hue = int(params["hue"][0])
                if "exp" in params:
                    state.exp = int(params["exp"][0])
                if "con" in params:
                    state.con = int(params["con"][0])
                if "csat" in params:
                    state.csat = int(params["csat"][0])
                if "chue" in params:
                    state.chue = int(params["chue"][0])
                if "sep" in params:
                    state.sep = int(params["sep"][0])
                if "yb" in params:
                    state.yb = int(params["yb"][0])
                if "wb" in params:
                    state.wb = int(params["wb"][0])

                state.css_filter = compute_css_filter()
                body = (
                    f"ver={BUILD}\n"
                    f"mode={state.mode}\n"
                    f"depth_ft={state.depth_ft}\n"
                    f"red={state.red:.2f}\n"
                    f"green={state.green:.2f}\n"
                    f"blue={state.blue:.2f}\n"
                    f"sat={state.sat:.2f}\n"
                    f"hue={state.hue}\n"
                    f"exp={state.exp}\n"
                    f"con={state.con}\n"
                    f"csat={state.csat}\n"
                    f"chue={state.chue}\n"
                    f"sep={state.sep}\n"
                    f"yb={state.yb}\n"
                    f"wb={state.wb}\n"
                    f"css={state.css_filter}\n"
                ).encode("ascii")

            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/snapshot":
            with state.lock:
                proc = state.latest_proc
            if proc is None:
                self.send_response(503)
                self.end_headers()
                return
            ok, snap = cv2.imencode(".jpg", proc, [cv2.IMWRITE_JPEG_QUALITY, SNAP_JPEG_Q])
            if not ok:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Disposition", "inline; filename=borewell_snap.jpg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(snap.tobytes())
            return

        if path == "/rawsnap":
            with state.lock:
                raw = state.latest_raw
            if raw is None:
                self.send_response(503)
                self.end_headers()
                return
            ok, jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpg.tobytes())
            return

        if path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    with state.lock:
                        jpg = state.latest_jpg
                    if jpg is not None:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
                    time.sleep(1.0 / FPS_TARGET)
            except (BrokenPipeError, ConnectionResetError):
                return

        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[SERVER] Listening on http://{HOST}:{PORT} (build {BUILD})", flush=True)
    server.serve_forever()