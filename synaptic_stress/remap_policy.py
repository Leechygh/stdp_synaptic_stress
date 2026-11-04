"""Cycle-boundary routing policy; permanent faults make the switch irreversible."""


def effective_remap_method(strategy, cycle, failed_at_start):
    if cycle == 1:
        return "no_remap"
    if strategy == "spread_until_failure":
        return "no_remap" if failed_at_start > 0 else "spread_stress"
    return strategy
