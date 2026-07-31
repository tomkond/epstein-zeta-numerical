#!/usr/bin/env python3
"""Create the four publication figures from ``all_samples.csv``.

The CUDA executable performs the numerical work and writes all raw and
normalized values to one CSV file.  This script is deliberately separate from
the CUDA computation: it only controls typography and presentation.

Figures
-------
1. ``M_Q(T_N)`` and ``S_1(T_N)+S_2(T_N)``, both divided by
   ``T_N (log T_N)^3``.
2. ``M_Q(T_N)-S_1(T_N)`` and ``S_2(T_N)``, both divided by
   ``T_N (log T_N)^3``.
3. For ``Q_0(x,y)=x^2+y^2``, ``S_1(T_N)`` and ``S_2(T_N)``, both divided by
   ``T_N (log T_N)^3``.
4. ``E_Q=M_Q-S_1-S_2`` divided by ``T_N (log T_N)^2``.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter


class PlotDataError(RuntimeError):
    """Raised when the numerical CSV is absent or malformed."""


@dataclass(frozen=True)
class NumericalData:
    """The height variable and all normalized series used by the figures."""

    height: np.ndarray
    moment_over_tlog3: np.ndarray
    formula_over_tlog3: np.ndarray
    after_first_over_tlog3: np.ndarray
    second_over_tlog3: np.ndarray
    class_first_over_tlog3: np.ndarray
    class_second_over_tlog3: np.ndarray
    error_over_tlog2: np.ndarray
    error_over_tlog: np.ndarray


_REQUIRED_COLUMNS = {
    "T",
    "M_D20_over_Tlog3",
    "S1plusS2_D20_over_Tlog3",
    "MminusS1_D20_over_Tlog3",
    "S2_D20_over_Tlog3",
    "S1_D4_over_Tlog3",
    "S2_D4_over_Tlog3",
    "E_D20_over_Tlog2",
    "E_D20_over_Tlog",
}


def read_numerical_data(path: Path) -> NumericalData:
    """Read and validate the normalized columns from ``all_samples.csv``."""

    if not path.is_file():
        raise PlotDataError(f"CSV file not found: {path}")

    columns: dict[str, list[float]] = {
        name: [] for name in _REQUIRED_COLUMNS
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise PlotDataError("The CSV file has no header row.")

        missing = sorted(_REQUIRED_COLUMNS.difference(reader.fieldnames))
        if missing:
            raise PlotDataError(
                "Missing required CSV columns: " + ", ".join(missing)
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                for name in _REQUIRED_COLUMNS:
                    columns[name].append(float(row[name]))
            except (TypeError, ValueError) as error:
                raise PlotDataError(
                    f"Nonnumeric value on CSV row {row_number}: {error}"
                ) from error

    arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in columns.items()
    }
    if arrays["T"].size < 2:
        raise PlotDataError("At least two numerical samples are required.")

    mask = np.ones(arrays["T"].shape, dtype=bool)
    for array in arrays.values():
        mask &= np.isfinite(array)
    mask &= arrays["T"] > 1.0
    if not np.any(mask):
        raise PlotDataError("No finite rows remain after validation.")

    order = np.argsort(arrays["T"][mask], kind="mergesort")

    def selected(name: str) -> np.ndarray:
        """Return one finite column in increasing height order."""

        return arrays[name][mask][order]

    return NumericalData(
        height=selected("T"),
        moment_over_tlog3=selected("M_D20_over_Tlog3"),
        formula_over_tlog3=selected("S1plusS2_D20_over_Tlog3"),
        after_first_over_tlog3=selected("MminusS1_D20_over_Tlog3"),
        second_over_tlog3=selected("S2_D20_over_Tlog3"),
        class_first_over_tlog3=selected("S1_D4_over_Tlog3"),
        class_second_over_tlog3=selected("S2_D4_over_Tlog3"),
        error_over_tlog2=selected("E_D20_over_Tlog2"),
        error_over_tlog=selected("E_D20_over_Tlog"),
    )


def configure_matplotlib(font_family: str) -> None:
    """Apply a compact, grayscale-safe style suitable for a number-theory paper."""

    matplotlib.rcParams.update(
        {
            "font.family": font_family,
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.labelsize": 11,
            "legend.fontsize": 9.3,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def horizontal_label(scale: float) -> str:
    """Return a natural horizontal-axis label for the selected scale."""

    if math.isclose(scale, 1.0):
        return r"height $T_N$"
    if math.isclose(scale, 1_000.0):
        return r"height $T_N$ (thousands)"
    if math.isclose(scale, 1_000_000.0):
        return r"height $T_N$ (millions)"
    return rf"height $T_N/{scale:g}$"


def marker_interval(number_of_points: int, requested_markers: int) -> int:
    """Choose a ``markevery`` interval from a target marker count."""

    if requested_markers <= 0:
        return number_of_points + 1
    return max(1, number_of_points // requested_markers)


def predicted_plateau(*series: np.ndarray) -> float:
    """Return a robust plateau prediction from the final 10% of the data."""

    point_count = series[0].size
    start = max(0, int(math.floor(0.9 * point_count)))
    tail = np.concatenate([values[start:] for values in series])
    return float(np.median(tail))


def add_plateau_line(axis: plt.Axes, value: float) -> None:
    """Draw a predicted plateau and place its value beside the vertical axis."""

    axis.axhline(
        value,
        color="0.28",
        linewidth=1.0,
        linestyle=(0, (5, 3)),
        zorder=1,
        label="_nolegend_",
    )
    axis.text(
        0.012,
        value,
        f"{value:.4f}",
        transform=axis.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color="0.20",
        fontsize=9.0,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        zorder=4,
    )


def prepare_axis(
    axis: plt.Axes,
    x_scale: float,
    *,
    zero_line: bool = False,
    show_xlabel: bool = True,
) -> None:
    """Apply common ticks, scientific formatting, grid lines, and borders."""

    if show_xlabel:
        axis.set_xlabel(horizontal_label(x_scale))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=4))

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    axis.yaxis.set_major_formatter(formatter)

    axis.grid(axis="y", linewidth=0.5, alpha=0.28)
    axis.set_axisbelow(True)
    axis.tick_params(
        direction="out",
        top=True,
        right=True,
        length=3.3,
        width=0.75,
    )
    if zero_line:
        axis.axhline(0.0, linewidth=0.8, linestyle=":", zorder=0)


def save_pdf(figure: plt.Figure, path: Path) -> None:
    """Save a vector PDF and close the Matplotlib figure."""

    figure.savefig(
        path,
        format="pdf",
        metadata={"Creator": "scripts/plot_figures.py"},
    )
    plt.close(figure)


def plot_moment_and_formula(
    data: NumericalData,
    output_directory: Path,
    x_scale: float,
    requested_markers: int,
) -> Path:
    """Create Figure 1: normalized moment and complete two-term expression."""

    x = data.height / x_scale
    markevery = marker_interval(data.height.size, requested_markers)

    figure, axis = plt.subplots(figsize=(6.35, 3.55), constrained_layout=True)
    axis.plot(
        x,
        data.moment_over_tlog3,
        linestyle="-",
        marker="o",
        markersize=2.5,
        markevery=markevery,
        label=r"moment $M_Q(T_N)$",
    )
    axis.plot(
        x,
        data.formula_over_tlog3,
        linestyle="--",
        label=r"two-term expression $S_{1,Q}(T_N)+S_{2,Q}(T_N)$",
    )
    add_plateau_line(
        axis,
        predicted_plateau(
            data.moment_over_tlog3,
            data.formula_over_tlog3,
        ),
    )
    prepare_axis(axis, x_scale)
    axis.set_ylabel(r"value divided by $T_N(\log T_N)^3$")
    axis.legend(loc="best", frameon=False, handlelength=3.0)

    path = output_directory / "figure1_M_and_S1plusS2_over_Tlog3.pdf"
    save_pdf(figure, path)
    return path


def plot_second_term(
    data: NumericalData,
    output_directory: Path,
    x_scale: float,
    requested_markers: int,
) -> Path:
    """Create Figure 2: normalized remainder after S_1 and the second term."""

    x = data.height / x_scale
    markevery = marker_interval(data.height.size, requested_markers)

    figure, axis = plt.subplots(figsize=(6.35, 3.55), constrained_layout=True)
    axis.plot(
        x,
        data.after_first_over_tlog3,
        linestyle="-",
        marker="o",
        markersize=2.5,
        markevery=markevery,
        label=r"after subtracting $S_{1,Q}$",
    )
    axis.plot(
        x,
        data.second_over_tlog3,
        linestyle="--",
        label=r"second term $S_{2,Q}(T_N)$",
    )
    add_plateau_line(
        axis,
        predicted_plateau(
            data.after_first_over_tlog3,
            data.second_over_tlog3,
        ),
    )
    prepare_axis(axis, x_scale)
    axis.set_ylabel(r"value divided by $T_N(\log T_N)^3$")
    axis.legend(loc="best", frameon=False, handlelength=3.0)

    path = output_directory / "figure2_MminusS1_and_S2_over_Tlog3.pdf"
    save_pdf(figure, path)
    return path


def plot_class_number_one(
    data: NumericalData,
    output_directory: Path,
    x_scale: float,
) -> Path:
    """Create Figure 3: the two signed class-number-one arithmetic terms."""

    x = data.height / x_scale

    figure, axis = plt.subplots(figsize=(6.35, 3.55), constrained_layout=True)
    axis.plot(
        x,
        data.class_first_over_tlog3,
        linestyle="-",
        label=r"first term $S_{1,Q_0}(T_N)$",
    )
    axis.plot(
        x,
        data.class_second_over_tlog3,
        linestyle="--",
        label=r"second term $S_{2,Q_0}(T_N)$",
    )
    add_plateau_line(
        axis,
        predicted_plateau(data.class_first_over_tlog3),
    )
    add_plateau_line(
        axis,
        predicted_plateau(data.class_second_over_tlog3),
    )
    prepare_axis(axis, x_scale, zero_line=True)
    axis.set_ylabel(r"value divided by $T_N(\log T_N)^3$")
    axis.legend(loc="best", frameon=False, handlelength=3.0)

    path = output_directory / "figure3_class_number_one_S1_S2_over_Tlog3.pdf"
    save_pdf(figure, path)
    return path


def plot_error_normalizations(
    data: NumericalData,
    output_directory: Path,
    x_scale: float,
) -> Path:
    """Create Figure 4 with E/[T(log T)^2]."""

    x = data.height / x_scale
    figure, axis = plt.subplots(
        figsize=(6.35, 3.55), constrained_layout=True
    )
    axis.plot(x, data.error_over_tlog2, linewidth=0.85)
    prepare_axis(axis, x_scale, zero_line=True)
    axis.set_ylabel(r"$E_Q(T_N)/[T_N(\log T_N)^2]$")

    path = output_directory / "figure4_error_over_Tlog2.pdf"
    save_pdf(figure, path)
    return path


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Create the four Epstein-zeta publication figures.",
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
        "--marker-count",
        type=int,
        default=45,
        help="approximate number of markers on the moment curves",
    )
    parser.add_argument(
        "--font",
        default="serif",
        help="Matplotlib font family",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Read the numerical CSV and create all four vector PDFs."""

    parser = build_argument_parser()
    arguments = parser.parse_args(argv)

    if arguments.x_scale <= 0.0:
        parser.error("--x-scale must be positive")
    if arguments.marker_count < 0:
        parser.error("--marker-count cannot be negative")

    csv_path = arguments.csv.expanduser().resolve()
    output_directory = (
        arguments.out.expanduser().resolve()
        if arguments.out is not None
        else csv_path.parent / "figures"
    )

    try:
        data = read_numerical_data(csv_path)
        output_directory.mkdir(parents=True, exist_ok=True)
        configure_matplotlib(arguments.font)
        written = [
            plot_moment_and_formula(
                data,
                output_directory,
                arguments.x_scale,
                arguments.marker_count,
            ),
            plot_second_term(
                data,
                output_directory,
                arguments.x_scale,
                arguments.marker_count,
            ),
            plot_class_number_one(
                data,
                output_directory,
                arguments.x_scale,
            ),
            plot_error_normalizations(
                data,
                output_directory,
                arguments.x_scale,
            ),
        ]
    except (OSError, PlotDataError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("Created:")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
