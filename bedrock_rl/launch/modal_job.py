"""Run a finite command on Modal and synchronize its workspace on return."""

import filecmp
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import stat
import sys
import tarfile
import tempfile
import time


def _ignored(path, patterns):
    # Relative pathlib patterns already match suffixes. A leading **/ in the
    # upload rules also matches zero directories, including the workspace root.
    path = PurePosixPath(path)
    return next((not pattern.startswith("!") for pattern in reversed(patterns)
                 if path.match(pattern.removeprefix("!").removeprefix("**/"))), False)


def _entries(root, patterns):
    for parent, dirs, files in os.walk(root):
        parent = Path(parent)
        dirs[:] = [name for name in dirs if not (parent / name).is_symlink()
                   and not _ignored((parent / name).relative_to(root), patterns)]
        for name in [*dirs, *files]:
            path = parent / name
            rel = path.relative_to(root)
            if not _ignored(rel, patterns) and not path.is_symlink() and (path.is_dir() or path.is_file()):
                yield rel, path


def _signature(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot(root, patterns):
    home = Path.home().resolve()
    broad = {home, *home.parents, Path(tempfile.gettempdir()).resolve(),
             *(Path(p).resolve() for p in ("/tmp", "/usr", "/var", "/etc", "/opt")),
             *(home / p for p in ("Documents", "Downloads", "Desktop", "Library", "AppData"))}
    if root in broad or any(_ignored(p, patterns) for p in (root, *root.parents)):
        raise ValueError("Choose a dedicated project directory as the Modal job workspace")
    return {rel: _signature(path) for rel, path in _entries(root, patterns)}


def _collect(original, workspace, archive, patterns):
    with tarfile.open(archive, "w", dereference=True) as writer:
        for rel, path in _entries(workspace, patterns):
            before = original / rel
            if path.is_dir() and before.is_dir():
                continue
            if (path.is_file() and before.is_file()
                    and stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(before.stat().st_mode)
                    and filecmp.cmp(path, before, shallow=False)):
                continue
            writer.add(path, arcname=str(rel), recursive=False)


def _merge(root, archive, originals, patterns):
    import fcntl

    # Serializing local commits makes overlapping jobs see each other's updates.
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _merge_locked(root, archive, originals, patterns)
    finally:
        os.close(fd)


def _merge_locked(root, archive, originals, patterns):
    def validate(member, *, preflight=False):
        rel = Path(member.name)
        if (rel.is_absolute() or not rel.parts or ".." in rel.parts or
                not (member.isfile() or member.isdir()) or
                any(_ignored(p, patterns) for p in (rel, *rel.parents))):
            raise ValueError(f"Invalid workspace result {member.name!r}")
        path = root / rel
        if any((root / p).is_symlink() for p in (rel, *rel.parents)):
            raise ValueError(f"Refusing to replace symlink at {rel}")
        current = _signature(path)
        if not (member.isdir() and path.is_dir()) and current != originals.get(rel):
            # Independent jobs can build the same deterministic seed snapshot.
            # Keep the first file in place and still merge each job's own results.
            if (preflight and member.isfile() and current and stat.S_ISREG(current[2])
                    and stat.S_IMODE(current[2]) == (member.mode & 0o777)
                    and current[3] == member.size):
                with path.open("rb") as local, reader.extractfile(member) as remote:
                    if file_digest(local, "sha256").digest() == file_digest(remote, "sha256").digest():
                        return None
            raise ValueError(f"Local workspace changed at {rel}")
        if path.exists() and member.isdir() != path.is_dir():
            raise ValueError(f"Result changes file type at {rel}")
        return path

    with tarfile.open(archive) as reader:
        members = [m for m in reader.getmembers() if validate(m, preflight=True) is not None]
        for member in members:
            path = validate(member)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    with reader.extractfile(member) as source:
                        shutil.copyfileobj(source, out)
                    out.flush()
                    os.chmod(temp, member.mode & 0o777)
                    validate(member)
                    os.replace(temp, path)
                finally:
                    temp.unlink(missing_ok=True)


def _remote():
    """The same file runs inside the sandbox with only the Python standard library."""
    stage = Path(__file__).parent
    source = stage / "original"
    workspace = Path("/workspace")
    if sys.argv[1] == "prepare":
        workspace.mkdir(exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, workspace, dirs_exist_ok=True)
        for relative in json.loads((stage / "empty.json").read_text()):
            (workspace / relative).mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "collect":
        _collect(source, workspace, stage / "output.tar", json.loads(sys.argv[2]))
    elif sys.argv[1] == "run":
        if os.getpgrp() != os.getpid():
            os.setsid()
        (stage / "pid").write_text(str(os.getpid()))
        os.execvp(sys.argv[2], sys.argv[2:])
    elif sys.argv[1] == "stop" and (stage / "pid").exists():
        try:
            os.killpg(int((stage / "pid").read_text()), int(sys.argv[2]))
        except ProcessLookupError:
            pass


def _image(modal, job, temp):
    if job.image:
        return modal.Image.from_registry(job.image)
    from bedrock_rl.launch.modal import modal_cpu_dockerfile, modal_gpu_dockerfile

    root = job.source_root
    select = modal_gpu_dockerfile if job.target == "gpu" else modal_cpu_dockerfile
    dockerfile = temp / "Dockerfile"
    dockerfile.write_text(select((root / "Dockerfile").read_text()))
    pin = (root / "patches/netherite/PINNED_SHA").read_text().strip()
    from bedrock_rl.launch.uploads import DATA_UPLOAD_IGNORE

    docker_ignore = modal.FilePatternMatcher.from_file(root / ".dockerignore")

    def ignore(rel):
        return docker_ignore(rel) or (root / rel).is_symlink() or _ignored(rel, DATA_UPLOAD_IGNORE)

    return modal.Image.from_dockerfile(dockerfile, context_dir=root, ignore=ignore,
                                      build_args={"NETHERITE_SHA": pin})


def run_modal_job(job):
    """Run argv in its project directory. Return changed files and process status.

    Registry images must provide Python 3.11+ and sleep. Deleted paths and
    symlinks are never synchronized. Conflicting local edits keep their files.
    """
    if job.timeout > 86400:
        raise ValueError("Modal sandboxes support at most 24 hours, including result collection")
    cancel = job.cancel
    if cancel is not None and cancel.is_set():
        return 130
    import modal
    from modal.stream_type import StreamType

    from bedrock_rl.launch.uploads import DATA_UPLOAD_IGNORE

    root = Path(job.workspace).resolve()
    patterns = DATA_UPLOAD_IGNORE
    stage = "/tmp/bedrock-job"
    script = stage + "/worker.py"
    with tempfile.TemporaryDirectory(prefix="bedrock-modal-job-") as tmp:
        temp = Path(tmp)
        originals = _snapshot(root, patterns)
        if cancel is not None and cancel.is_set():
            return 130
        parents = {p.parent for p in originals}
        empty = [str(p) for p, info in originals.items() if stat.S_ISDIR(info[2]) and p not in parents]
        (temp / "empty.json").write_text(json.dumps(empty))
        app = modal.App.lookup("bedrock-rl-jobs", create_if_missing=True)
        image = _image(modal, job, temp)

        def ignore(rel):
            if rel not in originals:
                return True
            if not stat.S_ISDIR(originals[rel][2]) and _signature(root / rel) != originals[rel]:
                raise RuntimeError(f"Workspace changed while staging {rel}")
            return (root / rel).is_symlink()

        # Runtime mounts transmit files by content and keep inputs out of image layers.
        image = image.add_local_dir(root, stage + "/original", ignore=ignore)
        shutil.copyfile(__file__, temp / "worker.py")
        image = image.add_local_file(temp / "worker.py", script)
        image = image.add_local_file(temp / "empty.json", stage + "/empty.json")
        lifetime = min(86400, job.timeout + 600)
        sandbox = modal.Sandbox.create("sleep", "infinity", image=image, app=app, gpu=job.gpu,
                                       cpu=(job.cpu, job.cpu) if job.cpu is not None else None,
                                       memory=(job.memory_mb, job.memory_mb) if job.memory_mb is not None else None,
                                       timeout=lifetime, idle_timeout=300)
        try:
            command_deadline = time.monotonic() + lifetime - 300
            if cancel is not None and cancel.is_set():
                return 130
            fs = sandbox.filesystem

            def helper(*args):
                if sandbox.exec("python3", script, *args, stderr=StreamType.STDOUT).wait():
                    raise RuntimeError(f"Modal workspace {args[0]} failed")

            helper("prepare")
            if cancel is not None and cancel.is_set():
                return 130
            fs.make_directory(job.workdir, create_parents=True)
            secrets = [modal.Secret.from_dict(job.environment)]
            allowed = min(job.timeout, int(command_deadline - time.monotonic()))
            if allowed < 1:
                raise TimeoutError("Workspace staging exhausted the time available for the command")
            if allowed < job.timeout:
                print(f"Modal command timeout is {allowed}s to reserve five minutes for outputs",
                      file=sys.stderr, flush=True)
            proc = sandbox.exec("python3", script, "run", *job.command, workdir=job.workdir,
                                secrets=secrets, timeout=allowed,
                                stdout=StreamType.STDOUT, stderr=StreamType.STDOUT)
            try:
                while cancel is not None and proc.poll() is None and not cancel.wait(1):
                    pass
                if cancel is not None and cancel.is_set():
                    raise KeyboardInterrupt
                code = proc.wait()
            except KeyboardInterrupt:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if proc.poll() is not None:
                        break
                    helper("stop", str(int(sig)))
                    for _ in range(10):
                        if proc.poll() is not None:
                            break
                        time.sleep(0.2)
                if proc.poll() is None:
                    return 130
                code = 130
            helper("collect", json.dumps(patterns))
            # Modal streams through a sibling temporary file before replacing its target.
            # A private directory protects both files, including on shared hosts.
            recovery = Path(tempfile.mkdtemp(prefix="bedrock-modal-results-"))
            archive = recovery / "output.tar"
            try:
                fs.copy_to_local(stage + "/output.tar", archive)
            except BaseException:
                shutil.rmtree(recovery)
                raise
            try:
                _merge(root, archive, originals, patterns)
            except BaseException:
                print(f"Remote results retained at {archive}", file=sys.stderr, flush=True)
                raise
            shutil.rmtree(recovery)
            return 124 if code == -1 else code
        finally:
            sandbox.terminate(wait=True)


if __name__ == "__main__":
    _remote()
