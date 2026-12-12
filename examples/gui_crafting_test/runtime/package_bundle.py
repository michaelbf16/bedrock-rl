"""Export a private Minecraft client bundle from a running Linux crafting worker."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def running_client(run):
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc / "cwd").resolve() != run:
                continue
            args = (proc / "cmdline").read_bytes().decode().split("\0")
        except (FileNotFoundError, PermissionError, UnicodeError):
            continue
        if "GradleStart" in args and "-cp" in args:
            java = Path(args[0])
            compilers = [java.with_name("javac"), java.parents[2] / "bin/javac"]
            if os.environ.get("JAVA_HOME"):
                compilers.append(Path(os.environ["JAVA_HOME"]) / "bin/javac")
            system_javac = shutil.which("javac")
            if system_javac:
                compilers.append(Path(system_javac))
            for javac in compilers:
                if os.access(javac, os.X_OK):
                    return javac, args[args.index("-cp") + 1]
            raise ValueError("Set JAVA_HOME to a JDK 8 containing bin/javac.")
    raise ValueError("Start the native Linux worker in this Netherite checkout first.")


def package(netherite, cases, output):
    import yaml

    java = netherite.resolve() / "java"
    run = java / "Minecraft/run"
    cache = run / "gradle/caches/minecraft"
    javac, classpath = running_client(run)
    sys.path.insert(0, str(java))
    import mc_cli

    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary)
        lib = stage / "lib"
        lib.mkdir()
        remote = []
        for i, path in enumerate(map(Path, classpath.split(os.pathsep))):
            dest = lib / f"{i:02}-{path.name}"
            if path.name == "start" and path.is_dir():
                # ForgeGradle embeds absolute cache paths in the generated launcher.
                dest.mkdir()
                sources = []
                for old in path.rglob("*.java"):
                    src = dest / old.relative_to(path)
                    src.parent.mkdir(exist_ok=True, parents=True)
                    src.write_text(old.read_text().replace(str(cache), "/opt/crafting/minecraft"))
                    sources.append(src)
                subprocess.run([javac, "-cp", classpath, "-proc:none", "-d", dest, *sources], check=True)
                for src in sources:
                    src.unlink()
            elif path.is_file() and path.suffix == ".jar":
                dest.symlink_to(path)
            else:
                raise ValueError(f"Unexpected native classpath entry: {path}")
            remote.append("/opt/crafting/" + str(dest.relative_to(stage)))
        (stage / "classpath.txt").write_text(":".join(remote))
        (stage / "qrl_client.py").symlink_to(java / "qrl_client.py")
        (stage / "server.py").symlink_to(Path(__file__).resolve().with_name("server.py"))
        (stage / "cases.json").symlink_to(cases.resolve(strict=True))
        (stage / "client.jar").symlink_to(
            cache / "net/minecraft/minecraft/1.11.2/minecraft-1.11.2.jar")
        # Generate display/world settings from the benchmark profile, excluding user preferences.
        config = yaml.safe_load((java / "fast.yaml").read_text())
        config["world"].update(seed=2026120702, type="flat", structures=False)
        mc_cli.RUN = str(stage / "run")
        mc_cli.patch_options_txt(mc_cli.options_patch(config["video"], config["ui"]), False)
        mc_cli.write_launch_json(config, 25575, False, "fast")
        assets = Path("assets")
        index = assets / "indexes/1.11.json"
        files = [index]
        for obj in json.loads((cache / index).read_text())["objects"].values():
            digest = obj["hash"]
            if not re.fullmatch("[0-9a-f]{40}", digest):
                raise ValueError("Malformed Minecraft asset index.")
            files.append(assets / "objects" / digest[:2] / digest)
        mcp = cache / "de/oceanlabs/mcp/mcp_snapshot/20161220"
        files.extend(p.relative_to(cache) for p in mcp.rglob("*")
                     if p.suffix in (".csv", ".srg", ".exc"))
        # Stage next to the destination and install atomically after all files are present.
        output = output.resolve()
        with tempfile.NamedTemporaryFile(dir=output.parent) as staged:
            def drop_owner(info):
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                return info

            with tarfile.open(fileobj=staged, mode="w:gz", compresslevel=1, dereference=True) as archive:
                for path in stage.rglob("*"):
                    if path.is_file() or path.is_symlink():
                        archive.add(path, arcname=str(path.relative_to(stage)), recursive=False, filter=drop_owner)
                for path in sorted(set(files)):
                    archive.add(cache / path, arcname=str(Path("minecraft") / path), recursive=False, filter=drop_owner)
            staged.flush()
            os.link(staged.name, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netherite", required=True, type=Path)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    package(args.netherite, args.cases, args.output)
