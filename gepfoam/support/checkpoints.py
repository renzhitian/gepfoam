from pathlib import Path


def checkpoint_generation(path) -> int:
    """Extract the generation index from a checkpoint filename."""
    try:
        return int(Path(path).stem.split("_")[-1])
    except Exception as exc:
        raise ValueError(f"Bad checkpoint filename format: {Path(path).name}") from exc


def latest_generation_checkpoint(folder, pattern: str, *, ignore_bad_names: bool = False) -> Path:
    """Return the checkpoint with the largest parsed generation index."""
    folder_path = Path(folder)
    pickles = list(folder_path.glob(pattern))
    if not pickles:
        raise ValueError(f"No {pattern} found in directory {folder_path.resolve()}.")

    indexed = []
    for path in pickles:
        try:
            indexed.append((checkpoint_generation(path), path))
        except ValueError:
            if ignore_bad_names:
                continue
            raise

    if not indexed:
        raise ValueError(f"Could not parse generation id from files matching {pattern}")

    return max(indexed, key=lambda item: item[0])[1]


def generation_checkpoint_path(folder, prefix: str, population_size, generation) -> Path:
    """Build the checkpoint path for one population size and generation."""
    return Path(folder) / f"{prefix}_{population_size}_{generation}.pickle"
