"""Configuration registry for the complete Phase I.5 complementarity study."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    sources: tuple[str, ...]
    capacity_controlled: bool = False


A_SPECS = (
    ProbeSpec("A1_fpn0_pooled", ("fpn0",)),
    ProbeSpec("A2_fpn1_pooled", ("fpn1",)),
    ProbeSpec("A3_fpn2_native", ("fpn2",)),
    ProbeSpec("A4_fpn0_fpn1", ("fpn0", "fpn1")),
    ProbeSpec("A5_fpn0_fpn2", ("fpn0", "fpn2")),
    ProbeSpec("A6_fpn1_fpn2", ("fpn1", "fpn2")),
    ProbeSpec("A7_fpn0_fpn1_fpn2", ("fpn0", "fpn1", "fpn2")),
)
B_SPECS = (
    ProbeSpec("B1_fpn2_control", ("fpn2",), True),
    ProbeSpec("B2_pca_fpn2", ("fpn2",), True),
    ProbeSpec("B3_pca_fpn0_fpn2", ("fpn0", "fpn2"), True),
    ProbeSpec("B4_pca_fpn1_fpn2", ("fpn1", "fpn2"), True),
    ProbeSpec("B5_pca_fpn0_fpn1_fpn2", ("fpn0", "fpn1", "fpn2"), True),
)
SEEDS = (17, 29, 41)
ALL_SPECS = A_SPECS + B_SPECS


def train_run_count() -> int:
    # B1 reuses the A3 training run.
    return (len(ALL_SPECS) - 1) * len(SEEDS)
