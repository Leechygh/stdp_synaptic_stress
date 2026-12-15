"""Read complete campaign cycles, including explicitly truncated branches."""
import json


def resume_history(root, *, allow_empty=False):
    """Read completed legacy/new cycles without unpickling model checkpoints.

    A checkpoint plus metrics and all wear arrays marks a completed cycle. A
    partially written final cycle is returned for archival and retraining.
    """
    stages = sorted((int(p.name.split("_")[0]), p) for p in root.glob("*_*")
                    if p.is_dir() and p.name.split("_")[0].isdigit())
    saved_rows = {}
    summary_path = root / "summary.json"
    if summary_path.exists():
        try:
            rows = json.loads(summary_path.read_text())
            saved_rows = {int(row["epoch"]): row for row in rows}
            if len(saved_rows) != len(rows):
                raise ValueError("Duplicate cycles in summary.json")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid summary.json: {error}") from error
    required = ("metrics.json", "local_diehl_cook_conductance.pth",
                "cumulative_significant_updates.npy", "cumulative_absolute_changes.npy",
                "failed_synapses.npy", "connection_mask.npy")
    first_cycle = 1
    provenance_path = root / "branch_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance.get("single_cycle_source"):
            first_cycle = provenance["inherited_through_cycle"]
            if type(first_cycle) is not int or first_cycle < 1:
                raise ValueError("Invalid single-cycle branch origin")
    summary, last_stage, incomplete = [], None, []
    for cycle, stage in stages:
        if incomplete or cycle != first_cycle + len(summary):
            raise ValueError(f"Non-contiguous campaign or completed data after a partial cycle: {stage}")
        if not all((stage / name).is_file() for name in required):
            if cycle in saved_rows:
                raise ValueError(f"Summary lists cycle {cycle}, but its saved state is incomplete")
            incomplete.append(stage)
            continue
        metrics = json.loads((stage / "metrics.json").read_text())
        if metrics.get("epoch") != cycle:
            raise ValueError(f"Cycle number mismatch in {stage}")
        # Prefer exact historical summary rows; recover a row if interrupted after checkpoint save.
        row = saved_rows.get(cycle, {k: v for k, v in metrics.items()
                                    if not isinstance(v, (dict, list))})
        for key in ("accuracy", "cumulative_significant_updates", "cumulative_failed_synapses"):
            if row.get(key) != metrics.get(key):
                raise ValueError(f"Summary/metrics mismatch for {key} in cycle {cycle}")
        summary.append(row)
        last_stage = stage
    if set(saved_rows) - {row["epoch"] for row in summary}:
        raise ValueError("Summary refers to missing cycle directories")
    if not summary and (not allow_empty or first_cycle != 1):
        raise ValueError("No completed cycle available to resume")
    return summary, last_stage, incomplete


