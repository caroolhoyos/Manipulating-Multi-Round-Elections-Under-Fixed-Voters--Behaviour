from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping


WIDTH = 900
HEIGHT = 520
LEFT_MARGIN = 80
RIGHT_MARGIN = 30
TOP_MARGIN = 25
BOTTOM_MARGIN = 70
NUM_TICKS = 6


def _number(value: object, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Field {field!r} must contain a number.") from error

    if not isfinite(number):
        raise ValueError(f"Field {field!r} must contain a finite number.")
    return number


def _normalize_history(
    history_data: Iterable[Mapping[str, object]],
) -> list[dict[str, float]]:
    records = []
    for index, record in enumerate(history_data, start=1):
        records.append(
            {
                "generation": _number(record.get("generation", index), "generation"),
                "best_fitness": _number(record.get("best_fitness"), "best_fitness"),
                "average_fitness": _number(
                    record.get("average_fitness"), "average_fitness"
                ),
            }
        )

    if not records:
        raise ValueError("Cannot create a plot from an empty history.")
    return records


def _x_ticks(generations_count: list[float]) -> list[float]:
    if len(generations_count) == 1:
        return generations_count

    indexes = {
        round(index * (len(generations_count) - 1) / (NUM_TICKS - 1))
        for index in range(NUM_TICKS)
    }
    return [generations_count[index] for index in sorted(indexes)]


def _format_x_tick(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _create_svg(
    generations_count: list[float],
    values: list[float],
    destination: Path,
) -> None:
    plot_width = WIDTH - LEFT_MARGIN - RIGHT_MARGIN
    plot_height = HEIGHT - TOP_MARGIN - BOTTOM_MARGIN

    x_min = min(generations_count)
    x_max = max(generations_count)
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    y_min = min(0.0, min(values))
    y_max = max(2.0, max(values))
    if y_min == y_max:
        y_max = y_min + 1.0

    def x_coordinate(value: float) -> float:
        return LEFT_MARGIN + (value - x_min) * plot_width / (x_max - x_min)

    def y_coordinate(value: float) -> float:
        return TOP_MARGIN + (y_max - value) * plot_height / (y_max - y_min)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
        f'height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff" />',
    ]

    for index in range(NUM_TICKS):
        value = y_min + index * (y_max - y_min) / (NUM_TICKS - 1)
        y = y_coordinate(value)
        lines.append(
            f'<line x1="{LEFT_MARGIN}" y1="{y:.2f}" '
            f'x2="{WIDTH - RIGHT_MARGIN}" y2="{y:.2f}" stroke="#e5e7eb" />'
        )
        lines.append(
            f'<text x="{LEFT_MARGIN - 12}" y="{y + 4:.2f}" '
            f'text-anchor="end" font-size="12" fill="#4b5563">{value:.1f}</text>'
        )

    bottom_axis = HEIGHT - BOTTOM_MARGIN
    lines.extend(
        [
            f'<line x1="{LEFT_MARGIN}" y1="{TOP_MARGIN}" '
            f'x2="{LEFT_MARGIN}" y2="{bottom_axis}" stroke="#111827" />',
            f'<line x1="{LEFT_MARGIN}" y1="{bottom_axis}" '
            f'x2="{WIDTH - RIGHT_MARGIN}" y2="{bottom_axis}" stroke="#111827" />',
        ]
    )

    for value in _x_ticks(generations_count):
        x = x_coordinate(value)
        lines.append(
            f'<text x="{x:.2f}" y="{HEIGHT - 42}" text-anchor="middle" '
            f'font-size="12" fill="#4b5563">{_format_x_tick(value)}</text>'
        )

    points = " ".join(
        f"{x_coordinate(generation):.2f},{y_coordinate(value):.2f}"
        for generation, value in zip(generations_count, values)
    )
    lines.extend(
        [
            f'<polyline points="{points}" fill="none" stroke="#2563eb" '
            'stroke-width="3" />',
            f'<text x="{WIDTH / 2}" y="{HEIGHT - 18}" text-anchor="middle" '
            'font-size="14" fill="#111827">Generation</text>',
            f'<text x="18" y="{HEIGHT / 2}" text-anchor="middle" font-size="14" '
            f'fill="#111827" transform="rotate(-90 18 {HEIGHT / 2})">Fitness</text>',
            "</svg>",
        ]
    )

    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_convergence_plots(
    history_data: Iterable[Mapping[str, object]],
    output_dir: str | Path,
) -> dict[str, Path]:
    
    records = _normalize_history(history_data)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    generations_count = [record["generation"] for record in records]
    destinations = {
        "best_fitness_so_far": directory / "best_fitness_so_far.svg",
        "average_fitness_by_generation": directory / "average_fitness_by_generation.svg",
    }

    _create_svg(
        generations_count,
        [record["best_fitness"] for record in records],
        destinations["best_fitness_so_far"],
    )
    _create_svg(
        generations_count,
        [record["average_fitness"] for record in records],
        destinations["average_fitness_by_generation"],
    )
    return destinations
