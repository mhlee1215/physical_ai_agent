"""Tiny token-protected HTTP agent that runs ON the pod (stdlib only).
Env: AGENT_TOKEN (required), AGENT_PORT (default 8888), AGENT_ROOT (default /workspace).
POST /run   {"cmd": "..."}          -> {"id": ...}  (background bash, log in ROOT/logs/<id>.log)
GET  /log?id=..&tail=N              -> text
GET  /status?id=..                  -> {"running": bool, "rc": int|null}
PUT  /put?path=..                   -> write request body to file (relative to ROOT unless absolute)
GET  /get?path=..                   -> file bytes ;  GET /ls?path=.. -> json listing
Header X-Token must match AGENT_TOKEN.
"""
import hmac, json, os, subprocess, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ["AGENT_TOKEN"]
ROOT = os.environ.get("AGENT_ROOT", "/workspace")
LOGS = os.path.join(ROOT, "logs"); os.makedirs(LOGS, exist_ok=True)
PROCS = {}


def p(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


class H(BaseHTTPRequestHandler):
    def _ok(self):
        if not hmac.compare_digest(self.headers.get("X-Token", ""), TOKEN):
            self.send_response(401); self.end_headers(); return False
        return True

    def _send(self, body, code=200, ctype="application/octet-stream"):
        if isinstance(body, str): body, ctype = body.encode(), "text/plain"
        if isinstance(body, (dict, list)): body, ctype = json.dumps(body).encode(), "application/json"
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if not self._ok(): return
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/log":
            f = os.path.join(LOGS, q["id"] + ".log")
            data = open(f, "rb").read() if os.path.exists(f) else b""
            n = int(q.get("tail", 0)); return self._send(data[-n:] if n else data)
        if u.path == "/status":
            pr = PROCS.get(q["id"]); rc = pr.poll() if pr else None
            return self._send({"running": pr is not None and rc is None, "rc": rc})
        if u.path == "/get":
            f = p(q["path"])
            return self._send(open(f, "rb").read()) if os.path.isfile(f) else self._send("nf", 404)
        if u.path == "/ls":
            d = p(q.get("path", "."))
            return self._send([{"name": e, "size": os.path.getsize(os.path.join(d, e)), "dir": os.path.isdir(os.path.join(d, e))}
                               for e in sorted(os.listdir(d))] if os.path.isdir(d) else [])
        self._send("nf", 404)

    def do_POST(self):
        if not self._ok(): return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/run":
            rid = str(int(time.time() * 1000))
            lf = open(os.path.join(LOGS, rid + ".log"), "wb")
            PROCS[rid] = subprocess.Popen(["bash", "-lc", body["cmd"]], stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
            return self._send({"id": rid})
        self._send("nf", 404)

    def do_PUT(self):
        if not self._ok(): return
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query)); f = p(q["path"])
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            n = int(self.headers.get("Content-Length", 0))
            while n > 0:
                b = self.rfile.read(min(n, 1 << 20)); fh.write(b); n -= len(b)
        self._send({"ok": True})

    def log_message(self, *a): pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("AGENT_PORT", 8888))), H).serve_forever()
