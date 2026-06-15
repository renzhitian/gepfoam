from pathlib import Path


def evolution_variant_dir(local_optimizer: bool, linear_scaling: bool) -> str:
    """Return the report subdirectory for an evolution configuration."""
    if local_optimizer and linear_scaling:
        return "optimizer_linear_scaling"
    if local_optimizer:
        return "optimizer"
    if linear_scaling:
        return "linear_scaling"
    return "basic"


def reporting_file_path(
    reporting_path: str,
    stage: str,
    filename: str,
    *,
    local_optimizer: bool,
    linear_scaling: bool,
) -> str:
    """Return a file path inside the offline reporting directory."""
    if stage != "offline":
        raise ValueError("stage must be 'offline'")

    return str(
        reporting_stage_dir(
            reporting_path,
            stage,
            local_optimizer=local_optimizer,
            linear_scaling=linear_scaling,
        )
        / filename
    )


def reporting_stage_dir(
    reporting_path: str,
    stage: str,
    *,
    local_optimizer: bool,
    linear_scaling: bool,
) -> Path:
    """Return the directory used for one offline reporting stage."""
    if stage != "offline":
        raise ValueError("stage must be 'offline'")

    return (
        Path(reporting_path)
        / stage
        / evolution_variant_dir(local_optimizer, linear_scaling)
    )
