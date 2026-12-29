#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""
Compare the last replay_profiler.py stdout table in BEFORE and AFTER.

Behavior for future edits and regeneration:
- The formatting is inspired by shader-db's report-fossil.py.
  (https://gitlab.freedesktop.org/mesa/shader-db)
- Match traces by full name and metrics by heading and occurrence (#2, ...).
  Report unmatched and failed traces or metrics on stderr. Keep baseline order.
- Print signed 100 * (after / before - 1) per cell. Show . for equal values,
  new for a zero baseline and - for missing data. Hide unchanged columns.
  --absolute uses after minus before in ms, counts or percentage points.
- Give traces equal weight. Report the geometric mean of positive ratios or
  arithmetic mean of absolute deltas. Label the trace count for each metric
  "Traces in geomean" or "Traces in mean", respectively.
  Display filters never change these aggregates.
- Mark changes below --noise times sqrt(CV1^2/n1 + CV2^2/n2) with ~.
  Estimate n from Finished lines. Skip this heuristic without both CVs and
  run counts. Dim changes marked with ~.
- Color decreases green and increases red for timings and counters.
  Reverse the colors for counters with a trailing + in the original
  heading. Keep the marker in the name before any occurrence number.
  This affects only colors, including the mean or geomean row.
- --color=auto (default) uses ANSI colors and dimming only on terminals.
  --color=always forces them even in pipes. --color=never and --no-color
  disable both.
- --cv adds before -> after CVs in percent. --all includes unchanged columns.
  --columns selects headings, --sort orders by decreasing signed change,
  and --threshold hides small relative changes.
"""

import argparse
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Reading:
    value: Optional[Decimal]
    cv: Optional[Decimal]
    unit: str


@dataclass
class Report:
    headings: list
    rows: dict
    runs: Counter
    higher_is_better: set


def number(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"invalid measurement {text!r}") from None
    if not value.is_finite():
        raise ValueError(f"non-finite measurement {text!r}")
    return value


def reading(value, cv, kind):
    if value == cv == "-":
        return Reading(None, None, "")
    unit = "ms" if kind == "TimeMS" else ""
    if value.endswith("%"):
        value, unit = value[:-1], "pp"
    if cv == "n/a":
        variation = None
    elif cv.endswith("%"):
        variation = number(cv[:-1])
    else:
        raise ValueError(f"invalid CoeffV {cv!r}")
    return Reading(number(value), variation, unit)


def read_report(path):
    lines = path.read_text().splitlines()
    completed = Counter()
    header = None
    for i, line in enumerate(lines):
        match = re.match(r"Finished (.+) run \d+\. \(load time:", line)
        if match:
            completed[match[1]] += 1
        if line.split()[:3] == ["Name", "TimeMS", "CoeffV"]:
            header = i
            runs = completed
            completed = Counter()

    if not header:
        raise ValueError(f"{path}: no replay_profiler.py table")
    names = lines[header - 1].split()
    labels = lines[header].split()[1:]
    kinds = labels[::2]
    if (
        len(names) * 2 != len(labels)
        or any(k not in ("TimeMS", "Avg") for k in kinds)
        or labels[1::2] != ["CoeffV"] * len(names)
    ):
        raise ValueError(f"{path}: inconsistent table headings")

    # Keep repeated custom counter names separate, including names shared with timings.
    headings = []
    seen = Counter()
    higher_is_better = set()
    for name, kind in zip(names, kinds):
        seen[name] += 1
        key = name if seen[name] == 1 else f"{name}#{seen[name]}"
        headings.append(key)
        if kind == "Avg" and name.endswith("+"):
            higher_is_better.add(key)
    if len(set(headings)) != len(headings):
        raise ValueError(f"{path}: ambiguous counter headings after numbering duplicates")

    rows = {}
    for line in lines[header + 1:]:
        if not line.strip() or line.startswith("Total time:"):
            break
        # Trace names may contain spaces. Every result field is a single token.
        fields = line.rsplit(None, len(labels))
        if len(fields) != len(labels) + 1 or fields[0] in rows:
            raise ValueError(f"{path}: malformed or duplicate row {line!r}")
        name, cells = fields[0], fields[1:]
        if all(cell == "ERROR" for cell in cells):
            rows[name] = None
        else:
            rows[name] = {
                key: reading(value, cv, kind)
                for key, value, cv, kind in zip(headings, cells[::2], cells[1::2], kinds)
            }
    return Report(headings, rows, runs, higher_is_better)


@dataclass(frozen=True)
class Change:
    old: Reading
    new: Reading
    noise: Optional[float]

    @property
    def available(self):
        return self.old.value is not None and self.new.value is not None

    @property
    def delta(self):
        return self.new.value - self.old.value

    @property
    def percent(self):
        if self.delta == 0:
            return Decimal(0)
        if self.old.value == 0:
            return None
        return 100 * self.delta / self.old.value


def compare(before, after, headings):
    rows = {}
    for name in dict.fromkeys([*before.rows, *after.rows]):
        problems = []
        for label, report in (("before", before), ("after", after)):
            if name not in report.rows:
                problems.append(f"missing {label}")
            elif report.rows[name] is None:
                problems.append(f"failed {label}")
        if problems:
            print(f"{name}: {', '.join(problems)}", file=sys.stderr)
            continue

        changes = {}
        for key in headings:
            old, new = before.rows[name][key], after.rows[name][key]
            if old.value is not None and new.value is not None and old.unit != new.unit:
                raise ValueError(f"{name}: incompatible units for {key}")
            n1, n2 = before.runs[name], after.runs[name]
            noise = None
            if n1 and n2 and old.cv is not None and new.cv is not None:
                noise = math.sqrt(old.cv ** 2 / n1 + new.cv ** 2 / n2)
            changes[key] = Change(old, new, noise)
        rows[name] = changes
    return rows


def format_delta(value, unit):
    if value == 0:
        return "."
    digits = {"ms": 4, "pp": 3, "%": 2, "": 0}[unit]
    if unit == "%" and abs(value) < Decimal("0.01"):
        digits = 3
    if unit == "%" and abs(value) < Decimal("0.0005"):
        return f"{value:+.2e}%"
    return f"{value:+.{digits}f}{unit}"


def display(change, options):
    if not change.available:
        return "-"
    pct = change.percent
    if pct is not None and abs(pct) < Decimal(str(options.threshold)):
        return "."
    if options.absolute:
        text = format_delta(change.delta, change.old.unit)
    else:
        text = "new" if pct is None else format_delta(pct, "%")
    if pct and change.noise is not None and abs(pct) < options.noise * change.noise:
        text = "~" + text
    return text


def aggregate(changes, absolute):
    valid = [c for c in changes if c.available]
    if absolute:
        if not valid:
            return "-", "0"
        mean = sum(c.delta for c in valid) / len(valid)
        unit = valid[0].old.unit
        text = f"{mean:+.2f}" if not unit and mean else format_delta(mean, unit)
        return text, str(len(valid))
    ratios = [c.new.value / c.old.value for c in valid if c.old.value > 0 and c.new.value > 0]
    if not ratios:
        return "-", "0"
    mean_log = sum(ratio.ln() for ratio in ratios) / len(ratios)
    percent = 100 * (mean_log.exp() - 1)
    return format_delta(percent, "%"), str(len(ratios))


def print_table(title, headings, rows, footer=(), higher_is_better=None):
    names = [title, *rows, *(name for name, _ in footer)]
    left = max(map(len, names))
    widths = [max(map(len, column)) for column in zip(headings, *rows.values(), *(r for _, r in footer))]

    def line(name, cells, highlight=False):
        parts = [name.ljust(left)]
        for index, (text, width) in enumerate(zip(cells, widths)):
            field = text.rjust(width)
            if highlight and higher_is_better is not None:
                if text.startswith("~"):
                    field = f"\033[2m{field}\033[0m"
                elif text not in (".", "-"):
                    improved = text.startswith("-")
                    if headings[index] in higher_is_better:
                        improved = not improved
                    color = 32 if improved else 31
                    field = f"\033[{color}m{field}\033[0m"
            parts.append(field)
        print("  ".join(parts))

    line(title, headings)
    for name, cells in rows.items():
        line(name, cells, True)
    if footer:
        print("-" * (left + sum(widths) + 2 * len(widths)))
        for index, (name, cells) in enumerate(footer):
            line(name, cells, highlight=index == 0)


def cv_pair(change):
    def cv(reading):
        if reading.value is None:
            return "-"
        return "n/a" if reading.cv is None else f"{reading.cv:.3f}"

    return f"{cv(change.old)} -> {cv(change.new)}"


def report(before, after, options):
    common = [key for key in before.headings if key in after.headings]
    for label, log in (("before", before), ("after", after)):
        extra = [key for key in log.headings if key not in common]
        if extra:
            print(f"Only {label}: {', '.join(extra)}", file=sys.stderr)
    headings = [s.strip() for s in options.columns.split(",")] if options.columns else common
    for key in headings + ([options.sort] if options.sort else []):
        if key not in common:
            raise ValueError(f"no common metric {key!r}")
    rows = compare(before, after, headings)
    if not rows:
        raise ValueError("no successful traces in common")
    if options.sort:
        if options.sort not in headings:
            raise ValueError("--sort must select a displayed metric")

        def sort_key(name):
            change = rows[name][options.sort]
            if not change.available:
                return -math.inf
            if options.absolute:
                return change.delta
            return math.inf if change.percent is None else change.percent

        rows = dict(sorted(rows.items(), key=lambda item: sort_key(item[0]), reverse=True))

    def changed(key):
        for row in rows.values():
            c = row[key]
            if c.old.value != c.new.value or (options.cv and c.old.cv != c.new.cv):
                return True
        return False

    if not options.all and not options.columns:
        headings = [key for key in headings if changed(key) or key == options.sort]
    if not headings:
        print("No changes in common metrics.")
        return

    cells = {name: [display(row[key], options) for key in headings] for name, row in rows.items()}
    means, counts = zip(*(aggregate([r[key] for r in rows.values()], options.absolute) for key in headings))
    label = "Mean" if options.absolute else "Geomean"
    footer = [(label, means), (f"Traces in {label.lower()}", counts)]
    higher_is_better = None
    if options.color == "always" or (options.color == "auto" and sys.stdout.isatty()):
        higher_is_better = before.higher_is_better
    title = "ABSOLUTE DELTAS" if options.absolute else "PERCENTAGE DELTAS"
    print_table(title, headings, cells, footer, higher_is_better)
    if any(text.startswith("~") for row in cells.values() for text in row):
        print(f"~ below {options.noise:g}x estimated noise (using completed run counts)")
    if options.cv:
        print()
        variability = {name: [cv_pair(row[key]) for key in headings] for name, row in rows.items()}
        print_table("CoeffV (%)", headings, variability)


def main():
    parser = argparse.ArgumentParser(description="Compare two replay_profiler.py stdout logs.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--cv", action="store_true", help="show before and after CoeffV in percent")
    parser.add_argument("--absolute", action="store_true", help="show differences in ms, counts or percentage points")
    parser.add_argument("--all", action="store_true", help="include unchanged metrics")
    parser.add_argument("--columns", help="comma-separated metrics in display order")
    parser.add_argument("--sort", metavar="METRIC", help="sort by descending signed delta")
    parser.add_argument("--threshold", type=float, default=0, metavar="PCT", help="hide changes smaller than PCT percent")
    parser.add_argument("--noise", type=float, default=2, metavar="N", help="mark changes below N times noise (default 2)")
    color = parser.add_mutually_exclusive_group()
    color.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto",
        help="use ANSI colors and dimming (default: auto, only on terminals)",
    )
    color.add_argument("--no-color", dest="color", action="store_const", const="never", help="alias for --color=never")
    options = parser.parse_args()
    for value in (options.noise, options.threshold):
        if not math.isfinite(value) or value < 0:
            parser.error("--noise and --threshold must be finite and nonnegative")
    try:
        report(read_report(options.before), read_report(options.after), options)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
