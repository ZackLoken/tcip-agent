"""A per-plant delivery's numbers equal numbers worked by hand, for each aggregation rule.

A tiny project is built through the platform's own producers: three plants imaged five, four and
one times, a published bucket, a plant mapping of the captures, and one confirmed trait per
aggregation rule (median, mean, mode and sum). Each rule's per-image values are named by the image
stem they belong to, delivered as a per-plant CSV, and each plant's delivered value is compared
with the statistic worked here from the values of that plant's own images.
"""

from __future__ import annotations

import statistics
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
    from pathlib import Path

    from tcip_mcp.buckets import Bucket

IMAGES = {"PLANT_A": 5, "PLANT_B": 4, "PLANT_C": 1}
"""The captures taken at each plant's place, and so the per-image values each plant takes."""

CASES = {
    "median": (
        "stem",
        "stem_count",
        PER_PLANT_COUNT_AGGREGATE,
        "count",
        {
            "PLANT_A": [12, 3, 5, 9, 1],
            "PLANT_B": [8, 14, 2, 30],
            "PLANT_C": [6],
        },
        {"PLANT_A": 5.0, "PLANT_B": 11.0, "PLANT_C": 6.0},
    ),
    "mean": (
        "volume",
        "plant_volume",
        PER_PLANT_REGRESSION_AGGREGATE,
        "volume_est",
        {
            "PLANT_A": [1.0, 2.0, 6.0, 7.0, 9.0],
            "PLANT_B": [4.0, 5.0, 9.0, 6.0],
            "PLANT_C": [7.5],
        },
        {"PLANT_A": 5.0, "PLANT_B": 6.0, "PLANT_C": 7.5},
    ),
    "mode": (
        "mite",
        "big_bud_mite_damage",
        PER_PLANT_ORDINAL_AGGREGATE,
        "damage_rating",
        {
            "PLANT_A": [3, 1, 5, 1, 4],
            "PLANT_B": [5, 1, 5, 2],
            "PLANT_C": [1],
        },
        {"PLANT_A": 1.0, "PLANT_B": 5.0, "PLANT_C": 1.0},
    ),
    "sum": (
        "surface",
        "plant_surface_area",
        PER_PLANT_REGRESSION_AGGREGATE,
        "area_px",
        {
            "PLANT_A": [100.0, 250.0, 50.0, 25.0, 75.0],
            "PLANT_B": [40.0, 35.5, 10.0, 14.5],
            "PLANT_C": [12.25],
        },
        {"PLANT_A": 500.0, "PLANT_B": 100.0, "PLANT_C": 12.25},
    ),
}
"""Each aggregation rule's case: its trait, the phenotype it delivers (one crops.yml names for
COUNT_CROP, the crop the dataset is registered at), the delivery kind, the value key, each plant's
per-image values in the order of its stems, and each plant's value worked by hand from them.

Median: A's values sorted are 1, 3, 5, 9, 12, whose middle is 5; B's sorted are 2, 8, 14, 30,
whose middle two average (8 + 14) / 2 = 11; C's lone 6 is 6. Mean: A's 1.0 + 2.0 + 6.0 + 7.0 + 9.0
= 25.0 over 5 is 5.0; B's 4.0 + 5.0 + 9.0 + 6.0 = 24.0 over 4 is 6.0; C's lone 7.5 is 7.5. Mode:
A's 1 occurs twice and no other value does, B's 5 occurs twice and no other does, C's lone 1 is 1.
Sum: A's 100.0 + 250.0 + 50.0 + 25.0 + 75.0 = 500.0; B's 40.0 + 35.5 + 10.0 + 14.5 = 100.0; C's
lone 12.25 is 12.25."""


def test_the_hand_worked_values_tell_the_rules_apart() -> None:
    """For each plant imaged more than once, no other rule gives its case's expected value.

    A delivery that applied the wrong rule to a case would therefore deliver a different number,
    over the same per-image values.
    """
    rules = {
        "median": statistics.median,
        "mean": statistics.mean,
        "mode": statistics.mode,
        "sum": sum,
    }
    for aggregation, (*_head, values, want) in CASES.items():
        for plant in ("PLANT_A", "PLANT_B"):
            others = {
                rule: float(statistic(values[plant]))
                for rule, statistic in rules.items()
                if rule != aggregation
            }
            assert want[plant] not in others.values(), (
                aggregation,
                plant,
                others,
            )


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


def _stems_by_plant() -> dict[str, list[str]]:
    """Return the stems of the captures taken at each plant's place, in stem order.

    The captures' places are those ``plant_captures`` stands each stem at, and each plant's place
    is ``plant_positions``'s: the attribution here is by where the capture was taken.
    """
    from tests._chain_fixtures import plant_captures
    from tests._mapping_fixtures import plant_positions

    places = plant_positions(list(IMAGES))
    taken = plant_captures(IMAGES)
    return {
        plant: sorted(stem for stem, at in taken.items() if at == place)
        for plant, place in places.items()
    }


def _delivered(
    project: Path, bucket: Bucket, aggregation: str
) -> list[dict[str, str]]:
    """Deliver ``aggregation``'s case over ``bucket`` and return the CSV's rows.

    Each result names its image by the stem of a capture taken at the plant whose value it
    carries, so the per-image values reach the plant they were worked for only through the
    delivery's own attribution of that image.
    """
    from tcip_mcp.buckets import by_recorded_date
    from tcip_mcp.pipelines.postprocessing.aggregation import (
        deliver_per_plant_aggregate,
    )
    from tcip_mcp.pipelines.postprocessing.plant_mapping import (
        plant_mapping_disclosure,
    )
    from tcip_mcp.tools.delivery_tools import ImageObservation
    from tests._chain_fixtures import DATE, acknowledged

    _trait, phenotype, kind, key, values, _want = CASES[aggregation]
    stems = _stems_by_plant()
    results = [
        ImageObservation(date=DATE, stem=stem, value=value)
        for plant, plant_values in values.items()
        for stem, value in zip(stems[plant], plant_values, strict=True)
    ]
    plants = list(IMAGES)
    resolved = plant_mapping_disclosure(
        project, "valley", by_recorded_date([bucket]), plants
    )
    out = project / f"{aggregation}.csv"
    acknowledged(
        project,
        lambda ack: deliver_per_plant_aggregate(
            project,
            results,
            str(out),
            value_key=key,
            delivered_phenotype=phenotype,
            delivery_kind=kind,
            buckets=[bucket],
            plants=plants,
            mapping=resolved,
            door="test_delivery",
            acknowledgment_id=ack,
            actor=None,
        ),
    )
    return csv_rows(out)


def test_each_aggregation_rule_delivers_the_value_worked_by_hand(
    tmp_path: Path,
) -> None:
    """Each rule's delivered per-plant value equals the statistic worked from the plant's values.

    The same three plants, imaged five, four and one times, are delivered under one trait per
    rule. Each plant's delivered ``value`` equals the hand-worked median, mean, mode or sum of
    the values of its own images, and its ``n_images`` its image count.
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
            row["plant_id"]: (float(row["value"]), int(row["n_images"]))
            for row in _delivered(tmp_path, bucket, aggregation)
        }
        for aggregation in CASES
    }

    assert delivered == {
        aggregation: {plant: (want[plant], IMAGES[plant]) for plant in IMAGES}
        for aggregation, (*_head, want) in CASES.items()
    }
