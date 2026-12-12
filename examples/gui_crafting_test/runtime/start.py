"""Launch the native, private 1.11.2 crafting worker from a prepared Netherite checkout."""

import argparse
import os
from pathlib import Path
import secrets
import signal
import shlex
import socket
import subprocess
import sys
import time


def wait_for_game(proc, log, port):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Minecraft exited during startup. See {log}")
        if log.exists() and "launch settings applied" in log.read_text(
            errors="replace"
        ):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    return
            except OSError:
                pass
        time.sleep(1)
    raise TimeoutError(f"Minecraft did not become ready. See {log}")


def terminate(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cases",
        required=True,
        type=Path,
        help="Path to native-cases.json from the private dataset",
    )
    p.add_argument(
        "--minima",
        type=Path,
        help="Validate native witnesses before serving requests",
    )
    p.add_argument(
        "--minima-log",
        type=Path,
        help="Where to write the native witness replay report",
    )
    p.add_argument("--netherite", required=True, type=Path)
    p.add_argument("--state-dir", required=True, type=Path)
    p.add_argument("--port", default=27544, type=int)
    p.add_argument("--bridge-port", default=25575, type=int)
    p.add_argument(
        "--download-dependencies", action="store_true",
        help="Allow Gradle to fetch runClient dependencies on a fresh build.",
    )
    args = p.parse_args()
    if args.minima_log and not args.minima:
        p.error("--minima-log requires --minima")
    replay = []
    if args.minima:
        replay = ["--minima", str(args.minima.resolve())]
        if args.minima_log:
            replay.extend(["--minima-log", str(args.minima_log.resolve())])
    cases = args.cases.resolve()
    if not cases.is_file():
        p.error("supply the dataset eval/native-cases.json with --cases")
    root = args.netherite.resolve()
    state = args.state_dir.resolve()
    here = Path(__file__).resolve().parent
    java = root / "java"
    mc = java / "Minecraft"
    jar = (
        mc
        / "run/gradle/caches/minecraft/net/minecraft/minecraft/1.11.2/minecraft-1.11.2.jar"
    )
    if not jar.is_file():
        p.error(
            "bootstrap the official ForgeGradle cache in this checkout first"
        )
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    token = state / "runtime-token"
    if not token.exists():
        with open(
            token, "x", opener=lambda path, flags: os.open(path, flags, 0o600)
        ) as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    # A native game worker has no dependency on any model or dataset credentials.
    env = {
        name: os.environ[name]
        for name in (
            "HOME",
            "PATH",
            "JAVA_HOME",
            "DISPLAY",
            "XAUTHORITY",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "XDG_RUNTIME_DIR",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "LIBGL_DRIVERS_PATH",
            "LIBGL_ALWAYS_SOFTWARE",
            "MESA_GL_VERSION_OVERRIDE",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
        )
        if name in os.environ
    }
    native_options = [
        option
        for option in shlex.split(os.environ.get("JAVA_TOOL_OPTIONS", ""))
        if option.startswith(
            ("-Dorg.lwjgl.librarypath=", "-Dnet.java.games.input.librarypath=")
        )
        or option == "-Djavax.accessibility.assistive_technologies="
    ]
    if native_options:
        env["JAVA_TOOL_OPTIONS"] = shlex.join(native_options)
    env["PYTHONPATH"] = str(java)
    env["LIBGL_ALWAYS_SOFTWARE"] = env.get("LIBGL_ALWAYS_SOFTWARE", "1")
    env["MESA_GL_VERSION_OVERRIDE"] = env.get(
        "MESA_GL_VERSION_OVERRIDE", "2.1"
    )
    from server import verify_official_jar

    verify_official_jar(jar)
    subprocess.run(
        [sys.executable, str(here / "install_bridge.py"), str(java)],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            sys.executable,
            str(java / "mc_cli.py"),
            "--config",
            str(java / "fast.yaml"),
            "--set",
            "world.seed=2026120702",
            "--set",
            "world.type=flat",
            "--set",
            "world.structures=false",
            "--no-launch",
        ],
        cwd=java,
        env=env,
        check=True,
    )
    cmd = [
        str(mc / "gradlew"),
        "-g",
        "run/gradle",
        *([] if args.download_dependencies else ["--offline"]),
        "--no-daemon",
        "-x",
        "getAssets",
        "runClient",
        f"-PqrlPort={args.bridge_port}",
    ]
    if not os.environ.get("DISPLAY"):
        cmd = [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x720x24 +extension GLX +render -noreset -nolisten tcp",
            *cmd,
        ]
    log = state / "minecraft.log"
    children = []

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with log.open("w") as logfile:
            client = subprocess.Popen(
                cmd,
                cwd=mc,
                stdout=logfile,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            children.append(client)
            wait_for_game(client, log, args.bridge_port)
            time.sleep(2)
            svc = subprocess.Popen(
                [
                    sys.executable,
                    str(here / "server.py"),
                    "--cases",
                    str(cases),
                    "--client-jar",
                    str(jar),
                    "--port",
                    str(args.port),
                    "--bridge-port",
                    str(args.bridge_port),
                    "--token-file",
                    str(token),
                    *replay,
                ],
                cwd=state,
                env=env,
                start_new_session=True,
            )
            children.append(svc)
            print(
                f"Starting native worker at http://127.0.0.1:{args.port} with token file {token}.",
                flush=True,
            )
            while all(c.poll() is None for c in children):
                time.sleep(1)
            if any(c.returncode for c in children):
                raise RuntimeError(f"worker exited. See {log}")
    finally:
        for child in reversed(children):
            terminate(child)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
