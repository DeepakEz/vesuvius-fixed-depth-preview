"""Run the published PHerc 0343 inference at fixed full or compact depth schedules."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path


CALIBRATION_DEPTHS = (-15, -10, -5, 0, 5, 10, 15)
TARGET_DEPTH = 1
MODELS = ("dnative", "hybrid_3d2d-seed42", "hybrid_3d2d-seed43", "hecate")


def write_exact_sweep(stock, output):
    """Keep the stock workers and replace only their range-based depth selector."""
    source = stock.read_text(encoding="utf-8")
    here = 'HERE=$(cd "$(dirname "$0")" && pwd)'
    if source.count(here) != 1:
        raise ValueError("unrecognized stock sweep location setup")
    source = source.replace(here, 'HERE=${SWEEP_STOCK_DIRECTORY:?missing stock directory}')
    exact = '''depths(){
  local depths
  read -r -a depths <<< "${SWEEP_EXPLICIT_DEPTHS:?missing explicit depths}"
  printf '%s\\n' "${depths[@]}"
}
'''
    source, replaced = re.subn(r"(?ms)^depths\(\)\{[^\n]*\n.*?^\}\n", lambda _: exact, source)
    if replaced != 1:
        raise ValueError("unrecognized stock depth selector")
    output.parent.mkdir(parents=True, exist_ok=False)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(source)


def exact_environment(env, stock, depths):
    if not depths or len(set(depths)) != len(depths) or any(not -15 <= depth <= 15 for depth in depths):
        raise ValueError("depth schedule must contain distinct values in [-15, 15]")
    return dict(env, SWEEP_STOCK_DIRECTORY=str(stock.parent), SWEEP_EXPLICIT_DEPTHS=" ".join(map(str, depths)))


def run_until(command, env, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("paired sweep time cap reached")
    with subprocess.Popen(command, env=env, start_new_session=True) as process:
        try:
            code = process.wait(timeout=remaining)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Each stock sweep starts background model workers. Stop this entire
            # process group so the cap also applies to the inference children.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def expected_maps(surface, depths, name=None):
    name = surface.stem if name is None else name
    for depth in depths:
        for model in MODELS:
            if model == "hecate":
                stem, ext = f"{name}__{model}__L66zc{32.5 + depth:.2f}", ".png"
            else:
                stem, ext = f"{name}__{model}__L66s{25 + depth}", ".tif"
            for direction in ("", "_reverse"):
                yield stem + direction + ext


def arm_plan(sweep, surface, output, schedule):
    compact = [TARGET_DEPTH, *sorted(CALIBRATION_DEPTHS, key=lambda d: (abs(d), d))]
    depths = sorted(range(-15, 16), key=lambda d: (abs(d), d)) if schedule == "full" else compact
    command = ["bash", str(sweep), str(surface), str(output)]
    calibration = list(range(-15, 16)) if schedule == "full" else list(CALIBRATION_DEPTHS)
    return {
        "schedule": schedule, "calibration_depths": calibration, "target_depth": TARGET_DEPTH,
        "inference_depths": depths, "commands": [command],
    }


def run_arm(plan, surface, output, env, deadline):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"use an empty output directory for a timed run: {output}")
    start = time.monotonic()
    for command in plan["commands"]:
        run_until(command, env, deadline)
    plan["inference_wall_seconds"] = time.monotonic() - start
    expected = list(expected_maps(surface, plan["inference_depths"]))
    missing = [name for name in expected if not (output / name).is_file() or not (output / name).stat().st_size]
    if missing:
        raise RuntimeError(f"{plan['schedule']}: missing {len(missing)} maps, starting with {missing[0]}")
    actual = {file.name for file in output.iterdir() if file.suffix in {".tif", ".png"}}
    if actual != set(expected):
        raise RuntimeError(f"{plan['schedule']}: unexpected map files {sorted(actual - set(expected))}")
    job_rows = (output / "logs" / "timings.tsv").read_text(encoding="utf-8").splitlines()
    jobs = [(model, int(depth), int(status)) for model, depth, _, status in (row.split("\t") for row in job_rows)]
    wanted = {(model, depth, 0) for model in MODELS for depth in plan["inference_depths"]}
    if len(jobs) != len(wanted) or set(jobs) != wanted:
        raise RuntimeError(f"{plan['schedule']}: model timing ledger differs from the exact requested schedule")
    plan["checked_model_map_count"] = len(expected)
    with (output / "sweep_schedule.json").open("x", encoding="utf-8") as receipt:
        receipt.write(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_script", type=Path, help="Published run_depth_sweep.sh")
    parser.add_argument("surface", type=Path, help="66-layer source render")
    parser.add_argument("output", type=Path, help="Map directory for this arm")
    parser.add_argument("--schedule", choices=("compact", "full", "pair"), required=True)
    parser.add_argument("--time-cap-seconds", type=int, default=5400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sweep = args.sweep_script.resolve()
    surface = args.surface.resolve()
    output = args.output.resolve()
    if not sweep.is_file() or not surface.is_dir():
        parser.error("the sweep script or source render is missing")
    if args.time_cap_seconds <= 0:
        parser.error("time cap must be positive")

    # The public runner can spawn several model jobs. Both arms share one villa
    # worker and one Hecate worker on the reference 12 GB GPU.
    env = dict(os.environ, N_LAYERS="66", P_VILLA="1", P_HEC="1",
               MODELS=" ".join(MODELS))
    exact = output.parent / (output.name + "_control") / "exact_sweep.sh"
    arms = [(mode, output / mode) for mode in ("compact", "full")] if args.schedule == "pair" else [(args.schedule, output)]
    plans = [(arm_plan(exact, surface, directory, mode), directory) for mode, directory in arms]
    if args.dry_run:
        report = plans[0][0] if len(plans) == 1 else {"time_cap_seconds": args.time_cap_seconds,
                                                    "arms": [plan for plan, _ in plans]}
        print(json.dumps(report, indent=2))
        return
    if os.name != "posix":
        parser.error("live runs require the Linux inference environment")
    if any(directory.exists() and any(directory.iterdir()) for _, directory in plans):
        parser.error("each timed arm needs its own empty output directory")
    write_exact_sweep(sweep, exact)
    deadline = time.monotonic() + args.time_cap_seconds
    for plan, directory in plans:
        run_arm(plan, surface, directory, exact_environment(env, sweep, plan["inference_depths"]), deadline)


if __name__ == "__main__":
    main()
