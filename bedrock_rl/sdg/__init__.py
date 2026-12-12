"""Synthetic-data generation runtime and Minecraft expert components."""

from bedrock_rl.sdg.generation import (
    Case,
    CaseFile,
    CaseRejected,
    GenerationSpec,
    JSONLWriter,
    ProcessExecutor,
    RandomCases,
    SeedCases,
    SerialExecutor,
    ThreadExecutor,
    TrialGenerator,
)

# These public names are also YAML component paths. Resolve them only when
# requested so generic generators never initialize Minecraft or its experts.
_COMPONENTS = {
    "pipeline": (
        "DATA_SOURCE", "INTERFACE", "EpisodeDatasetGenerator", "ExpertPolicy",
        "ScriptedEpisodeGenerator", "SnapshotQualifier", "TaskVariantGenerator",
        "WorldFunctionCheck", "dataset_path", "load_episode_specs",
        "observable_action_summary",
    ),
    "policy": (
        "MinecraftController", "MovementProfile", "PolicyVeto",
        "SurvivalBehaviors", "SurvivalPolicy", "WallTorchRouteMixin",
        "movement_actions",
    ),
    "writers": (
        "ParquetWriter", "TrajectoryArtifactWriter", "TrajectorySFTWriter",
        "trajectory_sft_row", "trajectory_sft_rows",
    ),
}

__all__ = (
    "Case", "CaseFile", "CaseRejected", "GenerationSpec", "JSONLWriter",
    "ProcessExecutor", "RandomCases", "SeedCases", "SerialExecutor",
    "ThreadExecutor", "TrialGenerator",
    *_COMPONENTS["pipeline"], *_COMPONENTS["policy"], *_COMPONENTS["writers"],
)


def __getattr__(name):
    from importlib import import_module

    for module, exports in _COMPONENTS.items():
        if name in exports:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
