"""RunPod GraphQL control (REST host is unreachable from the sandbox). Never prints the API key.
  python runpod_ctl.py list | status ID | create-dry | create | terminate ID
Env: RUNPOD_API_KEY. `create` needs E0_CONFIRM_SPEND=yes (user approved: community L4, $0.44/h).
"""
import base64, json, os, secrets, sys, urllib.request

URL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def gql(q):
    req = urllib.request.Request(URL, json.dumps({"query": q}).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]})
    r = json.load(urllib.request.urlopen(req, timeout=60))
    if r.get("errors"): raise SystemExit("GraphQL error: " + json.dumps(r["errors"])[:500])
    return r["data"]


def create_query(token, dry=False, mem=int(os.environ.get("E0_MEM", "32"))):
    agent = base64.b64encode(open(os.path.join(os.path.dirname(__file__), "pod_agent.py"), "rb").read()).decode()
    start = f"bash -c 'echo {agent} | base64 -d > /agent.py && python3 /agent.py'"
    esc = start.replace("\\", "\\\\").replace('"', '\\"')
    MEM = mem; CLOUD = os.environ.get("E0_CLOUD", "COMMUNITY")
    return f'''mutation {{ podFindAndDeployOnDemand(input: {{
      cloudType: {CLOUD}, gpuCount: 1, gpuTypeId: "NVIDIA L4", name: "e0-reward-fooling",
      imageName: "{IMAGE}", containerDiskInGb: 80, volumeInGb: 60, volumeMountPath: "/workspace",
      minVcpuCount: 8, minMemoryInGb: {MEM}, ports: "8888/http", startSsh: false,
      dockerArgs: "{esc}",
      env: [{{key:"AGENT_TOKEN", value:"{token}"}}, {{key:"MUJOCO_GL", value:"egl"}}, {{key:"PYOPENGL_PLATFORM", value:"egl"}}]
    }}) {{ id costPerHr machine {{ gpuDisplayName }} }} }}'''


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "list":
        print(json.dumps(gql("query { myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }"), indent=1))
    elif c == "status":
        print(json.dumps(gql('query { pod(input:{podId:"%s"}) { id desiredStatus costPerHr runtime { uptimeInSeconds } } }' % sys.argv[2]), indent=1))
    elif c == "create-dry":
        q = create_query("TOKEN"); print(f"query length={len(q)} (not sent)")
    elif c == "create":
        if os.environ.get("E0_CONFIRM_SPEND") != "yes": raise SystemExit("set E0_CONFIRM_SPEND=yes")
        tok = secrets.token_urlsafe(24)
        d = gql(create_query(tok))["podFindAndDeployOnDemand"]
        open(os.path.expanduser("~/.e0_pod.json"), "w").write(json.dumps({"id": d["id"], "token": tok}))
        os.chmod(os.path.expanduser("~/.e0_pod.json"), 0o600)
        print(json.dumps(d))
    elif c == "terminate":
        gql('mutation { podTerminate(input:{podId:"%s"}) }' % sys.argv[2]); print("terminated", sys.argv[2])
