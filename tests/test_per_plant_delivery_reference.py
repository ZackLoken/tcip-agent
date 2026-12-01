"""A per-plant delivery's numbers equal numbers worked by hand, for each aggregation rule.

A tiny project is built through the platform's own producers: three plants imaged three, two and
one times, a published bucket, a plant mapping of the captures, and one confirmed trait per
aggregation rule (median, mean, mode and sum). Each rule's per-image values are delivered as a
per-plant CSV, and each plant's delivered value is compared with the statistic worked here from
that plant's values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

from tcip_mcp.traits import (  # noqa: E402
    PER_PLANT_COUNT_AGGREGATE,
    PER_PLANT_ORDINAL_AGGREGATE,
    PER_PLANT_REGRESSION_AGGREGATE,
)
from tests import _trait_fixtures as fx, csv_rows  # noqa: E402
from tests._mapping_fixtures import COUNT_CROP  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

IMAGES = {"PLANT_A": 3, "PLANT_B": 2, "PLANT_C": 1}
"""The captures taken at each plant's place, and so the per-image values each plant takes."""

CASES = {
    "median": (
        "stem",
        "stem_count",
        PER_PLANT_COUNT_AGGREGATE,
        "count",
        {"PLANT_A": [12, 3, 5], "PLANT_B": [8, 14], "PLANT_C": [6]},
        {"PLANT_A": 5.0, "PLANT_B": 11.0, "PLANT_C": 6.0},
    ),
    "mean": (
        "volume",
        "plant_volume",
        PER_PLANT_REGRESSION_AGGREGATE,
        "volume_est",
        {"PLANT_A": [1.0, 2.0, 6.0], "PLANT_B": [4.0, 5.0], "PLANT_C": [7.5]},
        {"PLANT_A": 3.0, "PLANT_B": 4.5, "PLANT_C": 7.5},
    ),
    "mode": (
        "mite",
        "big_bud_mite_damage",
        PER_PLANT_ORDINAL_AGGREGATE,
        "damage_rating",
        {"PLANT_A": [3, 2, 3], "PLANT_B": [4, 4], "PLANT_C": [1]},
        {"PLANT_A": 3.0, "PLANT_B": 4.0, "PLANT_C": 1.0},
    ),
    "sum": (
        "surface",
        "plant_surface_area",
        PER_PLANT_REGRESSION_AGGREGATE,
        "area_px",
        {
            "PLANT_A": [100.0, 250.0, 50.0],
            "PLANT_B": [40.0, 35.5],
            "PLANT_C": [12.25],
        },
        {"PLANT_A": 400.0, "PLANT_B": 75.5, "PLANT_C": 12.25},
    ),
}
"""Each aggregation rule's case: its trait, the phenotype it delivers (one crops.yml names for
COUNT_CROP, the crop the dataset is registered at), the delivery kind, the value key, each plant's
per-image values, and each plant's value worked by hand from them.

The median of A's 12, 3, 5 sorted (3, 5, 12) is 5, of B's 8, 14 is (8 + 14) / 2 = 11, and C's lone
6 is 6. The mean of A's 1.0, 2.0, 6.0 is 9.0 / 3 = 3.0, of B's 4.0, 5.0 is 9.0 / 2 = 4.5, and C's
lone 7.5 is 7.5. The mode of A's 3, 2, 3 is 3 (twice), of B's 4, 4 is 4, and C's lone 1 is 1. The
sum of A's 100.0, 250.0, 50.0 is 400.0, of B's 40.0, 35.5 is 75.5, and C's lone 12.25 is 12.25."""


def _confirm_traits(project: Path) -> None:
    """Confirm one trait per rule of :data:`CASES`, each stating its aggregation and its kind."""
    for aggregation, (trait, phenotype, kind, key, _v, _w) in CASES.items():
        fx.propose_and_confirm(
            project,
            fx.with_floors(
                fx.entry(trait, (phenotype,), plant_aggregation=aggregation)
            ),
        )
        fx.seed_confirmed_aggregate(
            project,
            phenotype,
            value_keys=[key],
            delivery_kind=kind,
            **(
                {"measured_subject": "bud"}
                if kind == PER_PLANT_COUNT_AGGREGATE
                else {}
            ),
        )


def _delivered(
    project: Path, bucket: object, aggregation: str
) -> list[dict[str, str]]:
    """Deliver ``aggregation``'s case over ``bucket`` and return the CSV's rows."""
    from tests._chain_fixtures import deliver_acknowledged

    _trait, phenotype, kind, key, values, _want = CASES[aggregation]
    out = project / f"{aggregation}.csv"
    deliver_acknowledged(
        project,
        values,
        out,
        phenotype,
        value_key=key,
        delivery_kind=kind,
        buckets=[bucket],
    )
    return csv_rows(out)


def _by_plant(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Index ``rows`` by plant id, refusing a plant that has two rows."""
    indexed = {row["plant_id"]: row for row in rows}
    assert len(indexed) == len(rows)
    return indexed


def test_each_aggregation_rule_delivers_the_value_worked_by_hand(
    tmp_path: Path,
) -> None:
    """Each rule's delivered per-plant value equals the statistic worked from the plant's values.

    The same three plants, imaged three, two and one times, are delivered under one trait per
    rule. Each plant's delivered ``value`` equals the hand-worked median, mean, mode or sum of its
    own per-image values, and its ``n_images`` its image count.
    """
    from tests._chain_fixtures import unassessed_bucket

    _confirm_traits(tmp_path)
    bucket = unassessed_bucket(
        tmp_path,
        experiment_id="exp-reference",
        images=IMAGES,
        crop=COUNT_CROP,
    )

    delivered = {
        aggregation: {
            plant: (float(row["value"]), int(row["n_images"]))
            for plant, row in _by_plant(
                _delivered(tmp_path, bucket, aggregation)
            ).items()
        }
        for aggregation in CASES
    }

    assert delivered == {
        aggregation: {plant: (want[plant], IMAGES[plant]) for plant in IMAGES}
        for aggregation, (*_head, want) in CASES.items()
    }
