"""Place ordinary CLI invocations in the same environments available to Python callers."""

import argparse
import os
from pathlib import Path

from bedrock_rl import resources
from bedrock_rl.launch import ContainerJob, get_backend


def add_options(parser, *, gui=False):
    group = parser.add_argument_group("container execution")
    backend_flags = ("--backend", "--env") if gui else ("--backend",)
    group.add_argument(*backend_flags, metavar="PROVIDER",
                       help="docker (default), modal, or a backend factory import path")
    group.add_argument("--image", help="custom runtime image in place of the stock Bedrock image")
    group.add_argument("--workspace", type=Path, help="project inputs and outputs (default: current directory)")
    group.add_argument("--forward-env", action="append", default=[], metavar="NAME",
                       help="pass a named environment variable to the job without putting its value in argv")
    group.add_argument("--job-cpus", type=float, metavar="N", help="CPU allocation")
    group.add_argument("--job-memory-mb", type=int, metavar="MB", help="memory allocation")
    group.add_argument("--job-gpu", metavar="DEVICE", help="local GPU selection or Modal GPU type")
    group.add_argument("--job-timeout", type=int, metavar="SECONDS", help="container lifetime")


def _managed_elsewhere(args):
    return (getattr(args, "episode_service", False) and args.mode == "live"
            or getattr(args, "modal", False) or getattr(args, "modal_scout", False))


def _inner_args(argv, args):
    # Child options after the literal -- are opaque to Bedrock.
    split = argv.index("--") if "--" in argv else len(argv)
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    gui = getattr(args, "episode_service", False)
    add_options(options, gui=gui)
    if not gui and hasattr(args, "env"):
        options.add_argument("-e", "--env", action="append", default=[])
    settings, inner = options.parse_known_args(argv[:split])
    env = {}
    for item in getattr(settings, "env", []):
        name, sep, value = item.partition("=")
        if not sep and name not in os.environ:
            raise ValueError(f"environment variable is unset: {name}")
        env[name] = value if sep else os.environ[name]
        inner.extend(("--env", name))
    return inner + argv[split:], env


def _workspace(args):
    if args.workspace is not None:
        return args.workspace.expanduser().resolve()
    cwd = Path.cwd()
    # From another project, an absolute manifest still owns its relative inputs.
    config = getattr(args, "config", None)
    if config is None and getattr(args, "eval_cmd", None) != "gui-crafting":
        config = getattr(args, "manifest", None)
    if config and Path(config).is_absolute() and not Path(config).is_relative_to(cwd):
        return Path(config).resolve().parent
    return cwd


def _replay_workspace(shard, workspace, inner, *, allow_external):
    """Map a standalone shard into the job, keeping explicit workspaces authoritative."""
    if shard.is_relative_to("/workspace"):
        return workspace
    path = (workspace / shard).resolve()
    if not path.is_relative_to(workspace):
        if not allow_external:
            raise ValueError(f"path outside the job workspace: {path}. Include it under --workspace.")
        workspace = path.parent
    # Map the resolved path even when the caller reached this directory via "..".
    for i, arg in enumerate(inner):
        if arg == "--parquet":
            inner[i + 1] = str(path)
        elif arg.startswith("--parquet="):
            inner[i] = "--parquet=" + str(path)
    return workspace


def _map_argument(value, workspace, source, destinations, *, output=False):
    if value.startswith("--set="):
        return "--set=" + _map_argument(value[6:], workspace, source, destinations)
    key, sep, tail = value.partition("=") if not value.startswith("/") else ("", "", value)
    text = tail if sep else value
    output = output or text in destinations or key in ("--records-out", "--dump-actions")
    # Translate absolute workspace paths including --flag=PATH and --set key=PATH.
    if text.startswith("/"):
        path = Path(text)
        if path.is_relative_to("/workspace"):
            if not Path(os.path.normpath(text)).is_relative_to("/workspace"):
                raise ValueError(f"path outside the job workspace: {path}")
        elif (path := path.resolve()).is_relative_to(workspace):
            text = str(Path("/workspace") / path.relative_to(workspace))
        elif not output and source and path.is_relative_to(source) and path.exists():
            text = str(Path("/opt/bedrock-rl") / path.relative_to(source))
        else:
            raise ValueError(f"path outside the job workspace: {path}. Include it under --workspace.")
    elif output and not (workspace / text).resolve().is_relative_to(workspace):
        raise ValueError(f"output outside the job workspace: {text}. Keep outputs under --workspace.")
    return key + sep + text if sep else text


def make_job(args, argv, *, settings=None, workspace=None):
    settings = args if settings is None else settings
    infer_workspace = workspace is None and settings.workspace is None
    workspace = _workspace(settings) if workspace is None else workspace
    source = resources.repo_root()
    inner, overrides = _inner_args(argv, args)
    env = {}
    for name in settings.forward_env:
        if name not in os.environ:
            raise ValueError(f"environment variable is unset: {name}")
        env[name] = os.environ[name]
    # Recorded model inference executes inside the finite job. Live GUI model
    # calls stay on their coordinator, outside the environment service.
    if getattr(args, "mode", None) == "recorded":
        local_stock_job = settings.backend in (None, "docker") and settings.image is None
        if args.manifest is None and args.parquet is not None:
            workspace = _replay_workspace(args.parquet, workspace, inner,
                                          allow_external=infer_workspace and local_stock_job)
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "HF_ENDPOINT", "HF_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
            if name in os.environ:
                env.setdefault(name, os.environ[name])
        if local_stock_job and args.parquet is None and "HF_TOKEN" not in env:
            # A container has its own Hub cache. Use the same login and opt-out
            # that the Hub client would use for a download on the coordinator.
            try:
                from huggingface_hub.utils import get_token_to_send
            except ModuleNotFoundError as exc:
                if exc.name != "huggingface_hub":
                    raise
            else:
                token = get_token_to_send(None)
                if token:
                    env["HF_TOKEN"] = token
    if workspace in (Path.home(), Path(workspace.anchor)):
        raise ValueError("choose a project directory with --workspace")
    env.update(overrides)
    destinations = {str(path) for field in ("output", "out", "summary", "svg", "output_dir")
                    if (path := getattr(args, field, None)) is not None}
    flags = [_map_argument(value, workspace, source, destinations,
                           output=i > 0 and inner[i - 1] in ("--records-out", "--dump-actions"))
             for i, value in enumerate(inner)]
    workdir = Path("/workspace")
    if settings is args and not settings.workspace and Path.cwd().is_relative_to(workspace):
        workdir /= Path.cwd().relative_to(workspace)
    docker = settings.backend in (None, "docker")
    gpu = settings.job_gpu
    if gpu is None and getattr(args, "needs_gpu", False):
        gpu = "any"
        if docker and "CUDA_VISIBLE_DEVICES" not in env:
            from bedrock_rl.launch.docker_job import scheduled_gpu
            gpu = scheduled_gpu()
    if docker and args.group == "train" and settings.image is None:
        for name in ("RAY_ADDRESS", "NNODES", "GPUS_PER_NODE"):
            if name in os.environ:
                env.setdefault(name, os.environ[name])
    target = "gpu" if gpu else getattr(args, "runtime_target", "cpu")
    return ContainerJob(command=("python", "-m", "bedrock_rl.cli", *flags),
                        workspace=workspace, workdir=str(workdir), source=source, image=settings.image,
                        target=target, gpu=gpu, env=env, cpu=settings.job_cpus,
                        memory_mb=settings.job_memory_mb, timeout=settings.job_timeout if settings.job_timeout is not None else 86400)


def dispatch(args, argv):
    """Return a container exit code, or None to run this command in the current process."""
    if args.group == "batch":
        return None
    requested = bool(args.backend or args.image or args.workspace or args.forward_env
                     or any(v is not None for v in (args.job_cpus, args.job_memory_mb, args.job_gpu, args.job_timeout)))
    if _managed_elsewhere(args):
        if getattr(args, "episode_service", False):
            if args.workspace or args.forward_env or args.job_gpu is not None:
                raise ValueError("live evaluation uses the coordinator's workspace and a CPU service")
        elif requested:
            raise ValueError("choose either generic container execution or the specialized Modal launcher")
        return None
    if getattr(args, "dry_run", False):
        return None
    inspect_only = any(getattr(args, key, False) for key in ("inspect_host", "check", "knobs"))
    if not requested and (inspect_only or os.environ.get("BRL_CONTAINER_IMAGE") == "1"):
        return None
    job = make_job(args, argv)
    return get_backend(args.backend or "docker").run(job)


def _trial_output(args, workspace):
    """Compare batch destinations without importing a trial's components."""
    import yaml

    def resolve(value, base):
        path = Path(value)
        if path.is_relative_to("/workspace"):
            return (workspace / path.relative_to("/workspace")).resolve()
        return (base / path).resolve()

    if args.output:
        return resolve(args.output, workspace)
    config = resolve(args.config, workspace)
    if not config.is_relative_to(workspace) or not config.is_file():
        # A custom image can supply the run manifest itself.
        return None
    document = yaml.safe_load(config.read_text())
    if isinstance(document, dict) and document.get("output"):
        return resolve(str(document["output"]), config.parent)
    return None


def batch(args):
    """Run independent commands in distinct containers through one bounded backend."""
    import yaml
    from bedrock_rl.cli.main import build_parser

    entries = yaml.safe_load(args.manifest.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("a batch manifest must list Bedrock argument lists")
    parser, _ = build_parser()
    workspace = args.workspace.expanduser().resolve() if args.workspace else args.manifest.resolve().parent
    jobs = []
    trial_outputs = {}
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, list) or not entry or not all(isinstance(s, str) for s in entry):
            raise ValueError("each batch entry must be a nonempty list of string arguments")
        split = entry.index("--") if "--" in entry else len(entry)
        child = parser.parse_args(entry[:split])
        if not hasattr(child, "fn") or child.group == "batch" or _managed_elsewhere(child):
            raise ValueError("batch entries must be finite workload commands; run coordinators directly")
        if split < len(entry) and not getattr(child, "passthrough", False):
            raise ValueError(f"{child.group} does not accept forwarded arguments")
        if child.forward_env or any(getattr(child, k) is not None for k in (
                "backend", "workspace", "image", "job_cpus", "job_gpu", "job_memory_mb", "job_timeout")):
            raise ValueError("specify container settings on the batch command")
        jobs.append(make_job(child, entry, settings=args, workspace=workspace))
        if child.group == "trial" and not child.check:
            output = _trial_output(child, workspace)
            if output is not None and not (args.n_concurrent == 1 and output.suffix == ".jsonl"):
                if output in trial_outputs:
                    raise ValueError(
                        f"batch trials {trial_outputs[output]} and {index} share output {output}. "
                        "Use distinct paths or append to a .jsonl file with --n-concurrent 1.")
                trial_outputs[output] = index
    codes = get_backend(args.backend or "docker").run_many(jobs, max_concurrent=args.n_concurrent)
    return next((code for code in codes if code), 0)
