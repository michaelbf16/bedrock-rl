"""Container and resource requirements for jobs and HTTP services."""

from dataclasses import dataclass, field
import math
from pathlib import Path, PurePosixPath
import re
from threading import Event


@dataclass(frozen=True)
class HTTPServiceSpec:
    command: tuple[str, ...]
    image: str = "debian:bookworm-slim"
    app_name: str = "bedrock-rl-services"
    port: int = 8080
    cpu: float = 1
    memory_mb: int = 512
    timeout: int = 3600
    startup_timeout: int = 240
    packages: tuple[str, ...] = ()
    python_version: str | None = None
    mounts: tuple[tuple[Path, str], ...] = ()
    # Optional env name for a private connection identity. Its _HEADER companion
    # names the header carrying that identity as a JSON string.
    identity_env: str | None = None
    platform: str | None = None

    def __post_init__(self):
        if not (0 < self.timeout <= 86400 and self.startup_timeout > 0):
            raise ValueError("Sandbox lifetime must be 1–86400 seconds and startup timeout positive.")
        if not self.command or not 0 < self.port <= 65535 or self.cpu <= 0 or self.memory_mb <= 0:
            raise ValueError("Supply a command, a valid HTTP port, and positive CPU and memory limits.")


@dataclass(frozen=True)
class ContainerJob:
    """A finite process with a writable project workspace on either provider."""

    command: tuple[str, ...]
    workspace: Path
    image: str | None = None
    source: Path | None = None
    target: str = "cpu"
    workdir: str = "/workspace"
    env: dict[str, str] = field(default_factory=dict, repr=False)
    cpu: float | None = None
    memory_mb: int | None = None
    gpu: str | None = None
    timeout: int = 86400
    cancel: Event | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.command, str) or not self.command or not all(isinstance(arg, str) for arg in self.command):
            raise ValueError("command must be a nonempty argument list")
        if self.target not in {"cpu", "gpu"}:
            raise ValueError("target must be cpu or gpu")
        if not Path(self.workspace).is_dir():
            raise ValueError(f"workspace must be an existing directory: {self.workspace}")
        path = PurePosixPath(self.workdir)
        if not path.is_relative_to("/workspace") or ".." in path.parts:
            raise ValueError("workdir must be inside /workspace")
        if ((self.cpu is not None and (not math.isfinite(self.cpu) or self.cpu <= 0))
                or (self.memory_mb is not None and self.memory_mb <= 0) or self.timeout <= 0):
            raise ValueError("CPU, memory and timeout must be positive")
        if any(not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", k) or not isinstance(v, str)
               for k, v in self.env.items()):
            raise ValueError("invalid container environment")

    @property
    def source_root(self):
        """The checkout used to build the stock image when no registry image was supplied."""
        from bedrock_rl import resources
        root = self.source or resources.repo_root()
        if root is None and (Path(self.workspace) / "patches/netherite/PINNED_SHA").is_file():
            root = self.workspace
        if root is None:
            raise ValueError("building the stock image needs the bedrock-rl checkout; choose an image with --image")
        return Path(root).resolve()

    @property
    def environment(self):
        """Only explicit variables enter the job alongside its runtime and workspace markers."""
        return {**self.env, "BRL_CONTAINER_IMAGE": "1", "BRL_JOB_WORKSPACE": "/workspace"}
