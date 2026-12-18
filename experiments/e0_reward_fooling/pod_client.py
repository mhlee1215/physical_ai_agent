"""Local client for pod_agent over https://<id>-8888.proxy.runpod.net"""
import json, os, sys, time, urllib.request

cfg = json.load(open(os.path.expanduser("~/.e0_pod.json")))
BASE = f"https://{cfg['id']}-8888.proxy.runpod.net"


def req(method, path, data=None, timeout=120):
    r = urllib.request.Request(BASE + path, data, {"X-Token": cfg["token"], "User-Agent": "curl/8.5.0"}, method=method)
    return urllib.request.urlopen(r, timeout=timeout).read()


def run(cmd): return json.loads(req("POST", "/run", json.dumps({"cmd": cmd}).encode()))["id"]
def log(i, tail=4000): return req("GET", f"/log?id={i}&tail={tail}").decode(errors="replace")
def status(i): return json.loads(req("GET", f"/status?id={i}"))
def put(local, remote): req("PUT", f"/put?path={remote}", open(local, "rb").read(), 600)
def get(remote, local):
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True); open(local, "wb").write(req("GET", f"/get?path={remote}", timeout=600))
def ls(path="."): return json.loads(req("GET", f"/ls?path={path}"))


def wait(i, poll=20, tail=1500):
    while status(i)["running"]: time.sleep(poll)
    print(log(i, tail)); return status(i)["rc"]


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run": i = run(sys.argv[2]); print(i); print("rc", wait(i))
    elif c == "log": print(log(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4000))
    elif c == "put": put(sys.argv[2], sys.argv[3])
    elif c == "get": get(sys.argv[2], sys.argv[3])
    elif c == "ls": print(json.dumps(ls(sys.argv[2] if len(sys.argv) > 2 else "."), indent=1))
