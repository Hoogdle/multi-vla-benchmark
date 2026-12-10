"""Single source of truth for the paired Desk 2x2 evaluation conditions."""

from __future__ import annotations

from dataclasses import dataclass

try:
    from .task_contract import MemoryBank, TaskPlan
    from .vlm_contract import ground_spatial_plan, validate_spatial_plan
except ImportError:  # Direct script/test invocation outside the package loader.
    from task_contract import MemoryBank, TaskPlan  # type: ignore
    from vlm_contract import ground_spatial_plan, validate_spatial_plan  # type: ignore


@dataclass(frozen=True)
class AblationCondition:
    vlm_on: bool
    memory_bank_on: bool

    @property
    def name(self) -> str:
        return f"vlm_{'on' if self.vlm_on else 'off'}__memory_{'on' if self.memory_bank_on else 'off'}"


CONDITIONS = tuple(
    AblationCondition(vlm_on, memory_on)
    for vlm_on in (False, True)
    for memory_on in (False, True)
)


def select_plan(
    condition: AblationCondition,
    *,
    fixed_baseline_plan: TaskPlan,
    learned_spatial_plan: dict | None,
    spatial_to_internal: dict[str, str],
) -> TaskPlan:
    """Choose only the planner input; downstream VLA policies stay identical."""

    if not condition.vlm_on:
        return fixed_baseline_plan
    if learned_spatial_plan is None:
        raise ValueError("VLM-on evaluation requires a learned spatial plan")
    validate_spatial_plan(learned_spatial_plan)
    return ground_spatial_plan(learned_spatial_plan, spatial_to_internal)


def make_memory_bank(condition: AblationCondition) -> MemoryBank:
    """Mask policy observations only; preserve READY/CLEAR physical arbitration."""

    return MemoryBank(enabled=condition.memory_bank_on)

