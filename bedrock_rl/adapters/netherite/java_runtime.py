"""Describe the bundled native Netherite Java crafting worker as an HTTP service."""

import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

from bedrock_rl.config.runtime import HTTPServiceSpec


_FILES = {"classpath.txt", "client.jar", "qrl_client.py", "server.py", "cases.json",
          "run/options.txt", "run/qrl_launch.json"}


def _check_bundle(bundle):
    found = set()
    cases_sha256 = None
    with tarfile.open(bundle, "r:gz") as archive:
        for entry in archive:
            path = PurePosixPath(entry.name)
            if entry.isdir() and not path.is_absolute() and ".." not in path.parts:
                continue
            name = str(path)
            allowed = (name in _FILES or
                       re.fullmatch(r"lib/\d+-[^/]+\.jar|lib/\d+-start/[\w/$]+\.class", name) or
                       name == "minecraft/assets/indexes/1.11.json" or
                       re.fullmatch(r"minecraft/assets/objects/[a-f0-9]{2}/[a-f0-9]{40}", name) or
                       re.fullmatch(r"minecraft/de/oceanlabs/mcp/mcp_snapshot/20161220/[\w./-]+\.(csv|srg|exc)", name))
            if not entry.isfile() or path.is_absolute() or ".." in path.parts or not allowed:
                raise ValueError(f"Unexpected file in native bundle: {path}")
            if name == "cases.json":
                if cases_sha256 is not None:
                    raise ValueError("Duplicate cases.json in native bundle.")
                with archive.extractfile(entry) as source:
                    cases = json.load(source)
                canonical = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
                cases_sha256 = hashlib.sha256(canonical).hexdigest()
            found.add(str(path))
    if not _FILES.issubset(found):
        raise ValueError("Incomplete native bundle. Rebuild it with package_bundle.py.")
    return cases_sha256


_WORKER_CASE_CHECK = """
import hashlib
import json
import sys

with open("cases.json", "rb") as source:
    canonical = json.dumps(json.load(source), sort_keys=True, separators=(",", ":")).encode()
if hashlib.sha256(canonical).hexdigest() != sys.argv[1]:
    raise SystemExit("Extracted case definitions differ from the validated native bundle.")
"""

_LAUNCH = """
set -eu
umask 077
mkdir -p /opt/crafting
cd /opt/crafting
printf '%s' "$BEDROCK_CONNECT_NONCE" > /tmp/runtime-token
unset BEDROCK_CONNECT_NONCE
tar -xzf /tmp/native.tgz
python -I - "$1" <<'PY'
""" + _WORKER_CASE_CHECK + """PY
shift
export DISPLAY=:11 LIBGL_ALWAYS_SOFTWARE=1 MESA_GL_VERSION_OVERRIDE=2.1
export JAVA_TOOL_OPTIONS="-Djavax.accessibility.assistive_technologies= -Dorg.lwjgl.librarypath=/usr/lib/jni -Dnet.java.games.input.librarypath=/usr/lib/jni"
Xvfb :11 -screen 0 1280x720x24 +extension GLX +render -noreset -nolisten tcp >/tmp/x11.log 2>&1 &
sleep 1
(cd run && exec java -Xmx2G -cp "$(cat ../classpath.txt)" GradleStart --username Player0) >/tmp/minecraft.log 2>&1 &
game=$!
for attempt in $(seq 1 120); do
    grep -q 'launch settings applied' /tmp/minecraft.log && break
    kill -0 "$game" || { tail -12 /tmp/minecraft.log >&2; exit 1; }
    sleep 1
done
grep -q 'launch settings applied' /tmp/minecraft.log || { echo 'Minecraft startup timed out.' >&2; exit 1; }
sleep 2
# Older bundles used a dedicated flag for their trusted identity header.
if python server.py --help | grep -q -- '--identity-header'; then
    set -- "$@" --identity-header "$BEDROCK_CONNECT_NONCE_HEADER"
else
    set -- "$@" --modal-connect
fi
exec python -u server.py --cases cases.json --client-jar client.jar --port 8080 \
    --token-file /tmp/runtime-token "$@"
"""


def crafting_service(bundle, *, timeout=3600, idle_timeout=None, expected_cases_sha256=None):
    """Run the supplied native cases, optionally requiring a benchmark's release digest."""
    idle_args = ()
    if idle_timeout is not None:
        if type(idle_timeout) is not int or not 0 < idle_timeout <= timeout:
            raise ValueError("Worker idle timeout must be a positive integer at most its lifetime.")
        idle_args = ("--idle-timeout", str(idle_timeout))
    bundle = Path(bundle).resolve()
    cases_sha256 = _check_bundle(bundle)
    if expected_cases_sha256 is not None and cases_sha256 != expected_cases_sha256:
        raise ValueError("Native bundle case definitions differ from the pinned crafting dataset.")
    return HTTPServiceSpec(
        command=("bash", "-c", _LAUNCH, "crafting", cases_sha256, *idle_args),
        app_name="bedrock-rl-crafting", image="eclipse-temurin:8-jre-jammy",
        platform="linux/amd64", python_version="3.11", port=8080, cpu=2, memory_mb=4096, timeout=timeout,
        packages=("xvfb", "libgl1-mesa-dri", "liblwjgl-java-jni", "libjinput-jni",
                  "ca-certificates", "libgl1", "libxrandr2", "libxxf86vm1", "libxtst6",
                  "libxi6", "libxrender1", "libfontconfig1", "libfreetype6",
                  "libasound2", "x11-xserver-utils", "x11-utils"),
        mounts=((bundle, "/tmp/native.tgz"),), identity_env="BEDROCK_CONNECT_NONCE",
    )
