"""Private loopback HTTP support for parallel, stateless Minecraft crafting sessions."""

import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import hashlib

# Mojang's 1.11.2 release manifest, downloads.client.sha1:
# https://piston-meta.mojang.com/v1/packages/fa3f6d94a9fad648ff97d18fd710997261a421e8/1.11.2.json
CLIENT_SHA1 = "db5aa600f0b0bf508aaf579509b345c4e34087be"


def setup_world(env):
    reset = env.reset(
        {
            "seed": 2026120702,
            "mode": "survival",
            "type": "flat",
            "structures": False,
        },
        timeout=180,
    )
    assert reset.get("ok"), reset
    result = env._cmd(
        {
            "cmd": "runcmds",
            "action": {
                "cmds": [
                    "gamerule sendCommandFeedback false",
                    "gamerule logAdminCommands false",
                    "gamerule doDaylightCycle false",
                    "gamerule doWeatherCycle false",
                    "gamerule doMobSpawning false",
                    "gamerule keepInventory true",
                    "difficulty peaceful",
                    "time set 6000",
                    "weather clear 1000000",
                    "gamemode 0 @p",
                    "tp @p 0.5 4 0.5 0 22",
                ]
            },
        }
    )
    assert result.get("ok") and not result.get("failed"), result
    result = env._cmd(
        {"cmd": "setblocks", "action": {"blocks": [[0, 4, 2, 58, 0]]}}
    )
    assert result.get("ok") and result.get("set") == 1, result
    for _ in range(20):
        env.step({})
    result = env._cmd({"cmd": "gldiag"})
    assert result.get("fbo_enabled"), result


def verify_official_jar(path):
    if hashlib.sha1(path.read_bytes()).hexdigest() != CLIENT_SHA1:
        raise ValueError(
            "the supplied client does not match the official Minecraft 1.11.2 release"
        )


class NativeRuntime:
    def __init__(self, cases, bridge_port):
        from qrl_client import NetheriteEnv

        self.env = NetheriteEnv(port=bridge_port)
        self.cases = cases
        self.ids_digest = hashlib.sha256(
            "\n".join(case["source_trajectory_id"] for case in cases).encode()
        ).hexdigest()
        self.lock = threading.Lock()

    def run(self, index, actions, state=None, render=True):
        if type(index) is not int or not 0 <= index < len(self.cases):
            raise ValueError("invalid case index")
        for action in actions:
            xy = action.get("coordinate")
            if (
                action.get("action") not in ("left_click", "right_click")
                or type(xy) is not list
                or len(xy) != 2
                or any(type(x) is not int or not 0 <= x <= 1000 for x in xy)
            ):
                raise ValueError("invalid mouse action")
        payload = {
            "spec": self.cases[index],
            "actions": actions,
            "render": render,
        }
        if state is not None:
            payload["state"] = state
        with self.lock:
            result = self.env._cmd({"cmd": "craft_eval", "action": payload})
            if not result.get("ok"):
                raise RuntimeError(str(result)[:400])
        return result


def check_witnesses(runtime, path, report_path):
    witnesses = json.loads(path.read_text())["cases"]
    if len(witnesses) != len(runtime.cases):
        raise ValueError("witness count differs from the native case count")
    failures = []
    moves = 0
    for index, (case, witness) in enumerate(zip(runtime.cases, witnesses)):
        actions = witness["witness"]
        if (
            witness["case_index"] != index
            or witness["trajectory_id"] != case["source_trajectory_id"]
            or len(actions) != witness["minimum_moves"]
        ):
            raise ValueError(f"witness does not match case {index}")
        moves += len(actions)
        if not runtime.run(index, actions, render=False)["solved"]:
            failures.append(index)
    report_path.write_text(
        json.dumps(
            {
                "cases": len(witnesses),
                "actions": moves,
                "failures": failures,
            },
            indent=2,
        )
        + "\n"
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} witnesses failed. See {report_path}"
        )


def serve(runtime, port, token, *, identity_header=None, idle_timeout=None):
    last_request = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def write_json(self, status, response):
            buf = json.dumps(response, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(buf))
            self.end_headers()
            self.wfile.write(buf)

        def authorized(self):
            nonlocal last_request
            if identity_header:
                actual = self.headers.get(identity_header, "")
                expected = json.dumps(token)
            else:
                actual = self.headers.get("Authorization", "")
                expected = "Bearer " + token
            if hmac.compare_digest(actual.encode(), expected.encode()):
                last_request = time.monotonic()
                return True
            self.write_json(401, {"error": "invalid runtime token"})
            return False

        def do_GET(self):
            if not self.authorized():
                return
            if self.path != "/health":
                self.write_json(404, {"error": "unknown endpoint"})
                return
            self.write_json(
                200,
                {
                    "ok": True,
                    "cases": len(runtime.cases),
                    "native_version": "1.11.2",
                    "dataset": "afterquery-research/gui-computer-use-crafting",
                    "official_jar_verified": True,
                    "case_ids_sha256": runtime.ids_digest,
                    "runtime_release": "forge-1.11.2-crafting-v1",
                },
            )

        def do_POST(self):
            if not self.authorized():
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 131072:
                    raise ValueError("invalid request size")
                req = json.loads(self.rfile.read(length))
                if self.path == "/start":
                    reply = runtime.run(req["case_index"], [])
                elif self.path == "/step":
                    reply = runtime.run(
                        req["state"]["case_index"],
                        [req["action"]],
                        req["state"],
                    )
                else:
                    self.write_json(404, {"error": "unknown endpoint"})
                    return
                self.write_json(200, reply)
            except (KeyError, ValueError, TypeError) as e:
                self.write_json(400, {"error": str(e)[:120]})
            except (ConnectionError, TimeoutError, RuntimeError) as e:
                self.write_json(503, {"error": str(e)[:400]})

        def log_message(self, *args):
            pass

    ThreadingHTTPServer.request_queue_size = 256
    host = "0.0.0.0" if identity_header else "127.0.0.1"
    with ThreadingHTTPServer((host, port), Handler) as server:
        if idle_timeout is None:
            server.serve_forever()
        else:
            while (remaining := last_request + idle_timeout - time.monotonic()) > 0:
                server.timeout = remaining
                server.handle_request()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--client-jar", type=Path, required=True)
    p.add_argument("--bridge-port", type=int, default=25575)
    p.add_argument("--minima", type=Path)
    p.add_argument(
        "--minima-log", type=Path, default=Path("minima-audit.json")
    )
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--port", type=int, default=27544)
    p.add_argument("--identity-header", help="Trusted authenticated proxy header carrying the token as JSON")
    p.add_argument("--modal-connect", action="store_const", const="X-Verified-User-Data",
                   dest="identity_header", help=argparse.SUPPRESS)
    p.add_argument("--idle-timeout", type=int)
    args = p.parse_args()
    verify_official_jar(args.client_jar)
    runtime = NativeRuntime(
        json.loads(args.cases.read_text()), args.bridge_port
    )
    setup_world(runtime.env)
    config = {
        "x": 0.5,
        "y": 4,
        "z": 0.5,
        "yaw": 0,
        "pitch": 22,
        "no_gravity": True,
    }
    pose = runtime.env._cmd({"cmd": "set_pose", "action": config})
    if not pose.get("ok"):
        raise RuntimeError("native camera positioning failed")
    if not runtime.env._cmd({"cmd": "reload_renderers"}).get("ok"):
        raise RuntimeError("native terrain rebuild failed")
    for _ in range(80):
        runtime.env.step({})
    if args.minima:
        check_witnesses(runtime, args.minima, args.minima_log)
    serve(runtime, args.port, args.token_file.read_text().strip(),
          identity_header=args.identity_header, idle_timeout=args.idle_timeout)
