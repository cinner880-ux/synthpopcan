"""Fit prepared municipal controls against one shared candidate pool."""

from __future__ import annotations

import csv
import math
import zlib
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile

import click
import numpy as np

from synthpopcan.cli_errors import FriendlyCommand
from synthpopcan.cli_output import write_json_object, write_output
from synthpopcan.workflows.preparation import publish_preparation

if TYPE_CHECKING:
    from synthpopcan.regional import RegionalInput


def _identifiers(values: np.ndarray, name: str) -> list[str]:
    if values.dtype.kind == "U" and values.ndim == 1 and values.size:
        labels = values.tolist()
        if len(set(labels)) == len(labels) and all(
            label.strip() and label == label.strip() and label.isprintable()
            for label in labels
        ):
            return labels
    raise ValueError(
        f"Supply {name} as a non-empty Unicode vector of unique, trimmed IDs."
    )


def _load_arrays(path: Path, names: set[str]) -> dict[str, np.ndarray]:
    """Reject incomplete, duplicate or pickled NPZ members before fitting."""
    try:
        source = np.load(path, allow_pickle=False)
        if not isinstance(source, np.lib.npyio.NpzFile):
            raise ValueError("Expected a collection of arrays.")
        with source:
            if set(source.files) != names or len(source.files) != len(names):
                raise ValueError(
                    "Check for missing, extra or repeated arrays. Expected "
                    + ", ".join(sorted(names))
                    + "."
                )
            arrays = {key: source[key] for key in sorted(names)}
            if not all(isinstance(array, np.ndarray) for array in arrays.values()):
                raise ValueError("Store each field as a NumPy array.")
            return arrays
    except (BadZipFile, EOFError, zlib.error) as exc:
        raise ValueError(
            "The regional .npz is incomplete or damaged. "
            "Restore or recreate the full archive before fitting."
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"Supply a prepared regional .npz with no pickled objects. {exc}"
        ) from exc


def _check_stack(name: str, values: np.ndarray, rows: int) -> None:
    if not values.ndim or values.shape[0] != rows or values.dtype.kind not in "biuf":
        raise ValueError(
            f"Supply a numeric {name} array with one row per municipality."
        )
    if name == "veto" and values.dtype.kind != "b":
        raise ValueError("Supply veto as a Boolean array.")
    if (
        name
        in {
            "baseline",
            "adult_reference",
            "protected",
            "seven_owners",
            "seven_renters",
            "two_person_tenure",
        }
        and values.dtype.kind not in "iu"
    ):
        raise ValueError(f"Supply {name} as an integer array.")
    if name in {"seven_owners", "seven_renters"} and values.ndim != 1:
        raise ValueError(f"Supply one {name} count per municipality.")
    if name == "two_person_tenure" and values.shape != (rows, 2):
        raise ValueError("Supply two_person_tenure as one owner/renter pair per row.")


def _read_region(path: Path) -> tuple[list[str], dict[str, RegionalInput]]:
    from synthpopcan.regional import Municipality, RegionalInput

    names = {field.name for field in fields(Municipality)}
    arrays = _load_arrays(
        path, names | {"municipalities", "candidate_ids", "veto", "protected"}
    )
    municipalities = _identifiers(arrays.pop("municipalities"), "municipalities")
    candidates = _identifiers(arrays.pop("candidate_ids"), "candidate_ids")
    for name, values in arrays.items():
        _check_stack(name, values, len(municipalities))
    if arrays["baseline"].shape != (len(municipalities), len(candidates)):
        raise ValueError("Align each baseline row with candidate_ids.")
    inputs = {}
    for i, area in enumerate(municipalities):
        data: dict[str, Any] = {key: arrays[key][i] for key in names}
        data["seven_owners"] = int(data["seven_owners"])
        data["seven_renters"] = int(data["seven_renters"])
        data["two_person_tenure"] = tuple(map(int, data["two_person_tenure"]))
        inputs[area] = RegionalInput(
            site=Municipality(**data),
            veto=arrays["veto"][i],
            protected=arrays["protected"][i],
        )
    return candidates, inputs


def _fit_and_write(
    prepared: Path, stage: Path, repair: bool, seconds: float
) -> dict[str, Any]:
    from synthpopcan.regional import fit_region

    candidates, inputs = _read_region(prepared)
    try:
        result = fit_region(inputs, repair=repair, seconds=seconds)
    except ImportError as exc:
        raise click.ClickException(
            "Regional fitting requires SciPy. Install it with "
            "python -m pip install 'synthpopcan[performance]'."
        ) from exc
    except ArithmeticError as exc:
        raise click.ClickException(
            f"Regional fit failed a numerical check. {exc} "
            "Review the prepared controls and protected starting households."
        ) from exc
    with (stage / "placements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("municipality", "candidate_id", "copies"))
        for area in inputs:
            counts = result.counts[area]
            writer.writerows(
                (area, candidates[i], int(counts[i])) for i in np.flatnonzero(counts)
            )
    write_json_object(stage / "report.json", result.report)
    return result.report


@click.command("fit-region", cls=FriendlyCommand)
@click.argument(
    "prepared", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--out",
    required=True,
    type=click.Path(path_type=Path),
    help="New output directory for placements.csv and report.json.",
)
@click.option(
    "--municipal-only",
    is_flag=True,
    help="Stop after municipal fitting and skip coordinated regional repair.",
)
@click.option(
    "--seconds",
    type=click.FloatRange(min=0, min_open=True),
    default=25.0,
    show_default=True,
    help="Time limit for each integer solver call.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["summary", "json"]),
    default="summary",
    show_default=True,
)
def fit_region_command(
    prepared: Path, out: Path, municipal_only: bool, seconds: float, output_format: str
) -> None:
    """Fit a prepared regional NPZ with coordinated repair of retained starts.

    Use the 54-cell municipal inputs and a shared candidate order. Install
    synthpopcan[performance] to enable the integer solver.
    """
    if not math.isfinite(seconds):
        raise click.BadParameter(
            "Use a finite positive time limit.", param_hint="--seconds"
        )
    arguments = [
        str(prepared),
        "--out",
        str(out),
        "--seconds",
        str(seconds),
        "--format",
        output_format,
    ]
    if municipal_only:
        arguments.append("--municipal-only")
    report = publish_preparation(
        out,
        (prepared,),
        lambda stage: _fit_and_write(prepared, stage, not municipal_only, seconds),
        {"operation": "fit-region", "arguments": arguments},
    )
    if output_format == "json":
        write_output(report, "json")
        return
    initial = report["initial_usage"]
    usage = report["usage"]
    click.echo(
        f"Municipal fits repaired: {report['repaired']:,}. "
        f"Protected starts retained: {report['retained']:,}."
    )
    click.echo(
        f"Cross-area repeats: {initial['cross_area_repeats']:,} to "
        f"{usage['cross_area_repeats']:,}. Local copies: {usage['local_copies']:,}. "
        f"Peak uses of one candidate: {usage['peak']:,}."
    )
    errors = report["renter_error_pp"]
    if errors and errors["n"]:
        click.echo(
            "Two-person renter-share absolute error in percentage points "
            f"(n={errors['n']}): mean {errors['mean']:.3f}, "
            f"median {errors['median']:.3f}, p95 {errors['p95']:.3f}, "
            f"maximum {errors['maximum']:.3f}."
        )
    else:
        click.echo("Two-person renter-share error unavailable (no comparable fits).")
    click.echo(f"Wrote placements and diagnostics to {out}.")
