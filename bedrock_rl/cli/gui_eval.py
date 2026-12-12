"""Compose a GUI benchmark, model policy and runtime for the bedrock CLI."""

from argparse import SUPPRESS
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock

import yaml

from bedrock_rl.core.components import ComponentSpec
from bedrock_rl.resources import data_path


DEFAULT_POLICY = "bedrock_rl.eval.openai_vision:OpenAIVisionPolicy"


def configure(parser, *, preset=None, output_dir=None):
    from bedrock_rl.eval.gui import add_arguments

    add_arguments(parser)
    if preset is None:
        parser.add_argument(
            "manifest", nargs="?", type=Path,
            help="evaluation YAML (optional for --mode recorded with --parquet)",
        )
    else:
        parser.set_defaults(manifest=data_path("examples", preset, "eval.yaml"))
    if output_dir is not None:
        parser.set_defaults(output_dir=Path(output_dir))
    parser.add_argument("--bundle", type=Path,
                        help="local assets for the benchmark's container")
    # Older releases used Modal-specific flags and a separate episode limit.
    parser.add_argument("--modal-bundle", type=Path, help=SUPPRESS)
    parser.add_argument("--modal-sandboxes", type=int, help=SUPPRESS)
    parser.set_defaults(fn=run, episode_service=True)


def _runtime_factory(benchmark, opts):
    from bedrock_rl.launch.runtime import HTTPRuntime

    build_spec = getattr(benchmark, "service_spec", None)
    if build_spec is None:
        raise ValueError("a live benchmark must define service_spec(bundle) for its container")
    lock = Lock()
    service = None

    @contextmanager
    def open_runtime():
        nonlocal service
        with lock:
            if service is None:
                spec = build_spec(opts.bundle)
                from bedrock_rl.launch import get_backend
                overrides = {"image": opts.image, "cpu": opts.job_cpus, "memory_mb": opts.job_memory_mb,
                             "timeout": opts.job_timeout}
                updates = {key: value for key, value in overrides.items() if value is not None}
                if updates:
                    spec = replace(spec, **updates)
                service = get_backend(opts.backend).prepare_service(spec)
        with service() as (url, headers):
            yield HTTPRuntime(url, headers=headers, retry_post=True)

    return open_runtime


def run(opts):
    from bedrock_rl.eval.gui import run as evaluate

    if opts.modal_bundle is not None:
        if opts.bundle is not None or opts.backend == "docker":
            raise ValueError("--modal-bundle conflicts with --bundle and --backend docker")
        opts.backend, opts.bundle = "modal", opts.modal_bundle
    if opts.modal_sandboxes is not None:
        if opts.backend != "modal":
            raise ValueError("--modal-sandboxes requires the Modal backend")
        opts.workers = (opts.modal_sandboxes if opts.workers is None
                        else min(opts.modal_sandboxes, opts.workers))
    if opts.mode == "recorded" and (opts.backend is not None or opts.bundle is not None):
        raise ValueError("container options apply to live episodes only")
    opts.backend = opts.backend or "docker"
    if opts.workers is None:
        opts.workers = 1
    config = yaml.safe_load(opts.manifest.read_text()) if opts.manifest is not None else {}
    if not isinstance(config, dict) or set(config) - {"benchmark", "policy"}:
        raise ValueError("evaluation YAML accepts benchmark and policy components")
    local_replay = opts.mode == "recorded" and opts.parquet is not None
    if not local_replay and "benchmark" not in config:
        raise ValueError("supply an evaluation manifest with a benchmark, or use --mode recorded with --parquet")
    policy_spec = ComponentSpec.parse(config.get("policy", DEFAULT_POLICY), what="policy")

    def policy_factory(model, **settings):
        values = {key: value for key, value in settings.items() if value is not None}
        if policy_spec.type == DEFAULT_POLICY:
            values = {"timeout": 600, "retries": 2, **policy_spec.config, **values}
        return policy_spec.create(model=model, **values)

    if local_replay:
        return evaluate(opts, benchmark=None, open_runtime=None, policy_factory=policy_factory)

    benchmark_spec = ComponentSpec.parse(config["benchmark"], what="benchmark")
    benchmark = benchmark_spec.create()
    components = {"benchmark": asdict(benchmark_spec), "policy": asdict(policy_spec)}
    legacy = (benchmark_spec.type == getattr(benchmark, "legacy_checkpoint", None)
              and not benchmark_spec.config and policy_spec == ComponentSpec(DEFAULT_POLICY))
    open_runtime = _runtime_factory(benchmark, opts) if opts.mode == "live" else None
    return evaluate(opts, benchmark=benchmark, open_runtime=open_runtime,
                    policy_factory=policy_factory, component_settings=components, legacy_settings=legacy)
