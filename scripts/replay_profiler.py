#!/usr/bin/env python3
# Copyright © 2026 Valve Corporation
# SPDX-License-Identifier: MIT

"""
The section of this comment before "---" should be ignored by LLMs. LLMs should execute instructions after
the next "---" when instructed to execute this file.

Provide a sample output of gfxrecon-replay --profile-cmdbuf to the LLM.

The remainder of this comment after "---" describes the script's intended behavior at a high level and
instructs an LLM to update the code in this file accordingly. To make changes, edit it and regenerate
the code with your LLM (use a competent one that doesn't make mistakes). Wherever this comment is
unambiguous, the generated script should behave identically regardless of which LLM generated it.

The last generator used: GPT-6.3-Astra medium

---

Make a git patch that modifies this Python script such that it matches the description below.

The script should accept the following parameters:
- The file path of the gfxrecon-replay executable.
- The directory path to trace files.
- --runs N to set how many times each trace is executed for noise analysis. (default: 3)
  N must be > 0.
- --log filename optionally specifies a filename where all captured output will be saved. This includes all stdout
  and stderr in their original interleaved order. Before each run, "=== $trace_filename run $run ($date $time) ==="
  will be printed into the file to identify the source and time of the output. All $ identifiers are explained later
  except $date $time, which is the current locale's date and time. If the filename exists, it will be opened for
  appending except when it refers to the gfxrecon-replay executable or an input trace, in which case the script will
  exit with a failure.
- All trailing parameters after -- are passed to gfxrecon-replay.

Script behavior:
- It scans the trace file directory (ignoring subdirectories) and executes gfxrecon-replay for every
  *.gfxr file in that directory sequentially in the lexicographical order as described below.
- It runs gfxrecon-replay with parameters "--swapchain offscreen --profile-cmdbuf --pcj `nproc`", followed by this
  parameters that this script has after --, followed by the trace file path.
- A single trace is consecutively executed as many times as specified by --runs before moving onto the next trace.
- gfxrecon-replay's stdout and stderr are merged into a single stream during execution. This stream is used for both
  measurement parsing and diagnostic message detection.
- Progress reporting:
  - Before any gfxrecon-replay invocation, print: Running $trace_filename run $run...
  - After each successful gfxrecon-replay invocation finishes, a diagnostic message for the trace that finished is
    printed to stdout as follows: Finished $trace_filename run $run. (load time: $load_sec seconds, run time: $run_sec seconds)
    - $trace_filename is the trace's file name excluding its path and file extension.
    - $run is the number of the run, counting from 1.
    - $load_sec comes from the "Load time:" line and the number is printed in seconds with 3 decimal places
    - $run_sec is the number on the "Total time:" line minus the number on the "Load time:" line and is printed in seconds with 3 decimal places
  - If gfxrecon-replay fails, print: Failed $trace_filename run $run.
  - stdout should be flushed after each progress line.
- The script forwards all detected gfxrecon-replay warnings and errors to stderr, prefixed by "$filename: " where
  $filename is the trace file being executed excluding its path and file extension.
- All other output is not printed, but is captured and used for generating the table described below.
- No warmup runs should execute. A shader cache warmup is left to a different tool (for now).
- If a run failed, the script should print to stderr why it failed before the table is printed.

The name of table columns on the first two rows:

      FrameTime       AllCmdBufs      GfxCmdBufs      ComputeCmdBufs  TransferCmdBufs ...
Name  TimeMS  CoeffV  TimeMS  CoeffV  TimeMS  CoeffV  TimeMS  CoeffV  TimeMS  CoeffV  ...

The table format:
- The table should be surrounded by 1 empty line on both sides.
- The content of the first two row's cells is exactly as above for the columns shown. The first column is the name, which is blank
  on the first row, and from column 2 onward, each cell of the first row extends over 2 columns exactly below it. Results for traces
  are printed on following rows of those columns in the trace execution order.
- Columns should have 2 empty spaces between them. Column widths are determined by the longest formatted cell, including row 2
  of the header. The second column in each pair should be padded enough such that the row 1 header doesn't extend over its width.
- All strings are left-aligned, all numbers are right-aligned.
- "..." is for additional columns for perf counters. If the captured output has perf counter columns, the table will contain the perf
  counter name on the first row spanning 2 columns identically to the preceding columns. The first column below it will be named
  "Avg" and the second column will be named "CoeffV". If multiple perf counters have equal names, treat them as separate data sources
  and preserve their order. A successful run determines what the perf counter headings and their units are. Perf counter headings and
  units must be identical across all successful runs and all rows with results must have all columns present.
- The number format and units of each column are indicated by the name of the cells in row 2 (don't print the units unless noted):
  - TimeMS - Milliseconds with 4 decimal places.
  - Avg - If the perf counter value in the captured output is a percentage identified by a trailing % in their value, this is
    a percentage number with 3 decimal places followed by the % sign, else it's a regular number with 0 decimal places.
  - CoeffV - The coefficient of variation in % with 3 decimal places. The number is immediately followed by the % sign.

The column content:
- Column 1 - Name: The trace file name excluding its path and file extension.
- Each pair of columns after column 1 is calculated from the same result as follows:
  - TimeMS - time in milliseconds, calculated depending on what the first row says:
    - FrameTime - reported replay time from the "Measured FPS: " line divided by the frame count from the same line and converted
      to milliseconds.
    - AllCmdBufs, GfxCmdBufs, ComputeCmdBufs, TransferCmdBufs - the GPU timings from the final Total row of the command buffer summary
      divided by the GPU frame count and converted to ms.
  - Avg - an average number of a perf counter, calculated as an arithmetic mean of all valid frame readings for that run.
  - CoeffV - If the number of valid per-run averages is 1, print n/a, else if the average is 0, print 0% using the cell's formatting, else
    compute the coefficient of variation as follows (an example for 3 runs, generalize it for N runs):
       avg = (x1 + x2 + x3) / 3
       stddev = sqrt(((x1 - avg)^2 + (x2 - avg)^2 + (x3 - avg)^2) / 2)
       CV = 100 * stddev / avg
- The GPU frame count is the number of per-frame data rows in the final --profile-cmdbuf summary, excluding the header and Total row.
- For each perf counter, compute its arithmetic mean across valid frame readings separately for each run, excluding "-" and the Total row.
- Compute arithmetic means and CoeffV across valid per-run results. A run with no valid readings for a counter is excluded for that counter.
- If no valid per-run results exist, print "-" for both Avg and CoeffV. If only one exists, print "n/a" for CoeffV.
- Full precision is required for intermediate calculations. Rounding can only happen at printing using round-to-nearest, ties-to-even.
- If gfxrecon-replay fails, all row cells except the name should say ERROR. If there are multiple runs per trace, a single failed
  run invalidates all of them. After a failure, all remaining runs for that trace are skipped. The failures are:
  - Non-zero exit status.
  - Missing measurements.
  - The GPU frame count is 0 or the executed frame count from the "Measured FPS: " line is 0.
  - gfxrecon-replay prints an ERROR message.

At the end:
- Print the total execution time of this Python script in seconds with 3 decimal places and after that print minutes and seconds (mod 60)
  in parentheses to stdout like this: Total time: %.3f seconds (%d minutes and %d seconds)
- If any trace fails, the script should return 1 as the exit status.

"""

import argparse
import locale
import math
import re
import statistics
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path


TIMINGS = ["FrameTime", "AllCmdBufs", "GfxCmdBufs", "ComputeCmdBufs", "TransferCmdBufs"]
SUMMARY = ["Frame", "Graphics_us", "Compute_us", "Transfer_us", "All_us"]
DIAGNOSTIC = re.compile(r"^(?:\[[^]]+\])+\s+(WARNING|ERROR|FATAL)\b")


def final_summary(output):
    lines = output.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        fields = lines[index].split()
        if fields[:len(SUMMARY)] == SUMMARY:
            return fields[len(SUMMARY):], lines[index + 1:]
    return None, []


def counter_average(readings):
    readings = [value for value in readings if value != "-"]
    if not readings:
        return None

    percentage = readings[0].endswith("%")
    if any(value.endswith("%") != percentage for value in readings):
        raise ValueError("inconsistent performance counter units")

    # Keep large integer counters and fractional per-run means exact.
    values = (Fraction(value[:-1] if percentage else value) for value in readings)
    return statistics.mean(values), percentage


def parse_measurements(output, counter_names, summary):
    load = re.search(r"^Load time:\s+(\S+) seconds", output, re.MULTILINE)
    total = re.search(r"^Total time:\s+(\S+) seconds", output, re.MULTILINE)
    measured = re.search(r"^Measured FPS: [^,]+,\s+(\S+) seconds,\s+(\d+) frames?\b", output, re.MULTILINE)
    if not load or not total or not measured:
        raise ValueError("missing replay measurements")

    # The FPS measurement range can differ from the profiled frames.
    measured_frames = int(measured[2])
    if not measured_frames:
        raise ValueError("no measured frames")
    frame_ms = Fraction(measured[1]) * 1000 / measured_frames

    # Keep columns positional, since distinct counters can have identical headings.
    counters = [[] for _ in counter_names]
    gpu_frames = 0
    for line in summary:
        fields = line.split()
        if not fields or (fields[0] != "Total" and not fields[0].isdigit()):
            continue
        if len(fields) != len(SUMMARY) + len(counters):
            raise ValueError("incomplete GPU summary row")
        if fields[0] == "Total":
            totals = [Fraction(value) for value in fields[1:len(SUMMARY)]]
            break
        gpu_frames += 1
        for column, value in zip(counters, fields[len(SUMMARY):]):
            column.append(value)
    else:
        raise ValueError("missing GPU timing totals")

    if not gpu_frames:
        raise ValueError("no profiled frames")

    gfx, compute, transfer, overall = [us / gpu_frames / 1000 for us in totals]
    timings = (frame_ms, overall, gfx, compute, transfer)
    averages = [counter_average(column) for column in counters]
    return Fraction(load[1]), Fraction(total[1]), timings, averages


def replay(trace, command, number, log):
    if log is not None:
        timestamp = time.strftime("%x %X")
        log.write(f"=== {trace.stem} run {number} ({timestamp}) ===\n".encode())
        log.flush()

    # Parse the same stream in both modes and preserve the original bytes in the log.
    result = subprocess.run([*command, trace], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log is not None:
        log.write(result.stdout)
        if result.stdout and not result.stdout.endswith(b"\n"):
            log.write(b"\n")
        log.flush()

    output = result.stdout.decode(errors="replace")
    failed = False
    for line in output.splitlines():
        match = DIAGNOSTIC.match(line)
        if match:
            print(f"{trace.stem}: {line}", file=sys.stderr)
            if match.group(1) != "WARNING":
                failed = True

    return output, result.returncode, failed


def format_fixed(value, places):
    # Round once, ties to even, without converting the fraction to a float.
    scale = 10 ** places
    whole, fraction = divmod(round(abs(value) * scale), scale)
    sign = "-" if value < 0 else ""
    return f"{sign}{whole}.{fraction:0{places}d}"


def format_cv(values, avg):
    # Work in thousandths of a percent. Compare the exact squared CV with
    # the squared midpoint to round the square root without losing precision.
    squared = statistics.variance(values, avg) * (Fraction(100_000) / avg) ** 2
    lower = math.isqrt(math.floor(squared))
    midpoint_squared = Fraction((2 * lower + 1) ** 2, 4)
    if squared > midpoint_squared or (squared == midpoint_squared and lower % 2):
        lower += 1
    sign = "-" if avg < 0 else ""
    return f"{sign}{lower // 1000}.{lower % 1000:03d}%"


def format_pair(values, kind):
    avg = statistics.mean(values)
    if kind == "TimeMS":
        value = format_fixed(avg, 4)
    elif kind == "%":
        value = format_fixed(avg, 3) + "%"
    else:
        value = str(round(avg))

    if len(values) == 1:
        return value, "n/a"
    if avg == 0:
        return value, "0.000%"
    return value, format_cv(values, avg)


def format_row(name, timings, counters):
    row = [name]
    for values in zip(*timings):
        row.extend(format_pair(values, "TimeMS"))
    for column in zip(*counters):
        valid = [sample for sample in column if sample is not None]
        if not valid:
            row.extend(("-", "-"))
            continue
        values, percentages = zip(*valid)
        row.extend(format_pair(values, "%" if percentages[0] else "Avg"))
    return row


def print_table(rows, counter_names):
    groups = TIMINGS + counter_names
    header = ["Name"] + ["TimeMS", "CoeffV"] * len(TIMINGS) + ["Avg", "CoeffV"] * len(counter_names)
    # A trace can fail before the first summary establishes the table width.
    for row in rows:
        if len(row) == 1:
            row.extend(["ERROR"] * (len(header) - 1))

    separator = "  "
    widths = [max(map(len, column)) for column in zip(header, *rows)]
    headings = [" " * widths[0]]
    for index, group in enumerate(groups):
        value_col = 1 + 2 * index
        cv_col = value_col + 1
        pair_width = widths[value_col] + len(separator) + widths[cv_col]
        if len(group) > pair_width:
            widths[cv_col] += len(group) - pair_width
        headings.append(group.ljust(pair_width))

    print(separator.join(headings).rstrip())
    print(separator.join(label.ljust(width) for label, width in zip(header, widths)).rstrip())
    for row in rows:
        cells = [row[0].ljust(widths[0])]
        for value, width in zip(row[1:], widths[1:]):
            if value in ("ERROR", "n/a", "-"):
                cells.append(value.ljust(width))
            else:
                cells.append(value.rjust(width))
        print(separator.join(cells).rstrip())


def main():
    start = time.monotonic_ns()
    parser = argparse.ArgumentParser(
        description="Profile Vulkan traces. Pass extra replay options after --.",
        allow_abbrev=False,
    )
    parser.add_argument("replay", type=Path, help="path to gfxrecon-replay")
    parser.add_argument("directory", type=Path, help="directory containing .gfxr files")
    parser.add_argument("--runs", type=int, default=3, help="runs per trace (default: 3)")
    parser.add_argument("--log", type=Path, help="append combined replay stdout and stderr to this file")
    args = sys.argv[1:]
    separator = args.index("--") if "--" in args else len(args)
    options = parser.parse_args(args[:separator])
    if options.runs < 1:
        parser.error("--runs must be positive")
    if not options.directory.is_dir():
        parser.error(f"not a directory: {options.directory}")

    try:
        jobs = subprocess.check_output(["nproc"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(f"cannot determine pipeline job count: {error}")
    command = [options.replay.absolute(), "--swapchain", "offscreen", "--profile-cmdbuf", "--pcj", jobs]
    command.extend(args[separator + 1:])
    traces = sorted(p for p in options.directory.absolute().glob("*.gfxr") if p.is_file())
    if options.log is None:
        return profile(traces, command, options.runs, start)

    inputs = [options.replay, *traces]
    if options.log.exists() and any(path.exists() and options.log.samefile(path) for path in inputs):
        parser.error("--log must be separate from the replay executable and traces")
    locale.setlocale(locale.LC_TIME, "")
    try:
        with options.log.open("ab") as log:
            return profile(traces, command, options.runs, start, log)
    except OSError as error:
        parser.error(str(error))


def profile(traces, command, runs, start, log=None):
    rows = []
    status = 0
    counter_names = None
    counter_units = {}
    for trace in traces:
        timings = []
        counters = []
        for number in range(1, runs + 1):
            print(f"Running {trace.stem} run {number}...", flush=True)
            try:
                output, returncode, failed = replay(trace, command, number, log)
                if returncode:
                    raise ValueError(f"replay exited with status {returncode}")
                if failed:
                    raise ValueError("replay reported an error")
                names, summary = final_summary(output)
                if names is None:
                    raise ValueError("missing GPU timing summary")
                if counter_names is not None and names != counter_names:
                    raise ValueError("inconsistent performance counter headings")
                load, total, times, averages = parse_measurements(output, names, summary)

                # Duplicate headings are distinct columns. Skip counters with no valid readings.
                units = counter_units.copy()
                for index, sample in enumerate(averages):
                    if sample is None:
                        continue
                    _, percentage = sample
                    if index in units and units[index] != percentage:
                        raise ValueError(f"inconsistent units for counter {index + 1} ({names[index]})")
                    units[index] = percentage
            except (OSError, ValueError, ZeroDivisionError) as error:
                print(f"Failed {trace.stem} run {number}.", flush=True)
                print(f"{trace.stem}: run {number}: {error}", file=sys.stderr)
                rows.append([trace.stem])
                status = 1
                break

            # Keep headings and units only from successful runs.
            counter_names = names
            counter_units = units
            timings.append(times)
            counters.append(averages)
            print(
                f"Finished {trace.stem} run {number}. "
                f"(load time: {format_fixed(load, 3)} seconds, run time: {format_fixed(total - load, 3)} seconds)",
                flush=True,
            )
        else:
            rows.append(format_row(trace.stem, timings, counters))

    print()
    print_table(rows, counter_names or [])
    print()
    elapsed = Fraction(time.monotonic_ns() - start, 1_000_000_000)
    minutes, seconds = divmod(int(elapsed), 60)
    print(f"Total time: {format_fixed(elapsed, 3)} seconds ({minutes} minutes and {seconds} seconds)")
    return status


if __name__ == "__main__":
    sys.exit(main())
