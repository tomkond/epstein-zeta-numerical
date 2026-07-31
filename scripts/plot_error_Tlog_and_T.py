#!/usr/bin/env python3
"""Plot the Epstein-zeta error term divided by T log T and by T."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_figures import configure_matplotlib, prepare_axis


class PlotDataError(RuntimeError):
    """Raised when the numerical CSV is absent or malformed."""


def read_error_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return finite, height-sorted T and E_D20 values from a sample CSV."""

    if not path.is_file():
        raise PlotDataError(f"CSV file not found: {path}")

    heights: list[float] = []
    errors: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise PlotDataError("The CSV file has no header row.")

        required = {"T", "E_D20"}
        missing = sorted(required.difference(reader.fieldnames))
        if missing:
            raise PlotDataError(
                "Missing required CSV columns: " + ", ".join(missing)
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                heights.append(float(row["T"]))
                errors.append(float(row["E_D20"]))
            except (TypeError, ValueError) as error:
                raise PlotDataError(
                    f"Nonnumeric value on CSV row {row_number}: {error}"
                ) from error

    height = np.asarray(heights, dtype=float)
    error = np.asarray(errors, dtype=float)
    mask = np.isfinite(height) & np.isfinite(error) & (height > 1.0)
    if not np.any(mask):
        raise PlotDataError("No finite rows with T > 1 remain after validation.")

    order = np.argsort(height[mask], kind="mergesort")
    return height[mask][order], error[mask][order]


def plot_error_normalizations(
    height: np.ndarray,
    error: np.ndarray,
    output_directory: Path,
    x_scale: float,
) -> Path:
    """Create a two-panel plot of E/(T log T) and E/T."""

    x = height / x_scale
    error_over_tlog = error / (height * np.log(height))
    error_over_t = error / height

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(6.35, 5.25),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(x, error_over_tlog, linewidth=0.85)
    prepare_axis(axes[0], x_scale, zero_line=True, show_xlabel=False)
    axes[0].set_ylabel(r"$E_Q(T_N)/[T_N\log T_N]$")
    axes[0].text(0.015, 0.88, "(a)", transform=axes[0].transAxes)

    axes[1].plot(x, error_over_t, linewidth=0.85)
    prepare_axis(axes[1], x_scale, zero_line=True)
    axes[1].set_ylabel(r"$E_Q(T_N)/T_N$")
    axes[1].text(0.015, 0.88, "(b)", transform=axes[1].transAxes)

    path = output_directory / "error_over_Tlog_and_T.pdf"
    figure.savefig(
        path,
        format="pdf",
        metadata={"Creator": "scripts/plot_error_Tlog_and_T.py"},
    )
    plt.close(figure)
    return path


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Plot E_Q(T) divided by T log T and by T.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "csv",
        type=Path,
        help="all_samples.csv produced by the CUDA executable",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory; default is a figures subdirectory beside the CSV",
    )
    parser.add_argument(
        "--x-scale",
        type=float,
        default=1000.0,
        help="divide T_N by this number on the horizontal axis",
    )
    parser.add_argument(
        "--font",
        default="serif",
        help="Matplotlib font family",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Read the numerical CSV and create the error-term PDF."""

    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    if not math.isfinite(arguments.x_scale) or arguments.x_scale <= 0.0:
        parser.error("--x-scale must be a positive finite number")

    csv_path = arguments.csv.expanduser().resolve()
    output_directory = (
        arguments.out.expanduser().resolve()
        if arguments.out is not None
        else csv_path.parent / "figures"
    )

    try:
        height, error = read_error_data(csv_path)
        output_directory.mkdir(parents=True, exist_ok=True)
        configure_matplotlib(arguments.font)
        written = plot_error_normalizations(
            height, error, output_directory, arguments.x_scale
        )
    except (OSError, PlotDataError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Created:\n  {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
