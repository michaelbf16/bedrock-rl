#!/usr/bin/env bash
# Run inside the bundle builder. /output holds private inputs and the finished archive.
set -euo pipefail
umask 077

cases=/output/eval/native-cases.json
bundle=/output/native-crafting.tgz
[[ -r "$cases" ]] || { echo "Download eval/native-cases.json into /output first." >&2; exit 1; }
[[ ! -e "$bundle" ]] || { echo "A bundle already exists at $bundle." >&2; exit 1; }

build_dir=/tmp/crafting-build
export GRADLE_USER_HOME="$build_dir/gradle" UV_PYTHON=/usr/bin/python3
mkdir -p "$HOME" "$build_dir"
cd "$build_dir"
git init -q netherite
git -C netherite fetch --depth 1 https://github.com/Infatoshi/netherite.git e78272703f38c823db917ea5e66ce336101499ae
git -C netherite checkout --detach -q FETCH_HEAD
python3 /opt/builder/install_bridge.py netherite/java
bash netherite/scripts/bootstrap_oracle.sh

# Use Ubuntu's native libraries for the build-host JVM, including on ARM.
export JAVA_TOOL_OPTIONS="-Djavax.accessibility.assistive_technologies= -Dorg.lwjgl.librarypath=/usr/lib/jni -Dnet.java.games.input.librarypath=/usr/lib/jni"
python3 /opt/builder/start.py --netherite netherite --state-dir worker --cases "$cases" --download-dependencies &
worker=$!
trap 'kill "$worker" 2>/dev/null || true; wait "$worker" || true' EXIT
deadline=$((SECONDS + 600))
while true; do
    if [[ -s worker/runtime-token ]] && curl --silent --fail --max-time 3 -o /dev/null \
            -H "Authorization: Bearer $(<worker/runtime-token)" http://127.0.0.1:27544/health; then
        break
    fi
    if ! kill -0 "$worker" 2>/dev/null; then
        tail -30 worker/minecraft.log >&2 || true
        wait "$worker"
        exit 1
    fi
    if ((SECONDS >= deadline)); then
        echo "Timed out waiting for the native Minecraft client." >&2
        tail -30 worker/minecraft.log >&2 || true
        exit 1
    fi
    sleep 2
done
python3 /opt/builder/package_bundle.py --netherite netherite --cases "$cases" --output "$bundle"
echo "Created $bundle"
