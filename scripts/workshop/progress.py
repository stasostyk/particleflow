"""Print a compact live view of an MLPF training run: loss and speed every few steps,
validation accuracy after each validation, and a summary at the end.

usage: python progress.py <experiment_dir> <pid of the training launcher>
"""

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

exp_dir, launcher_pid = Path(sys.argv[1]), int(sys.argv[2])
log_file = exp_dir / "train.log.0"  # log of rank 0; losses are already averaged over all GPUs
nodes, gpus_per_node = int(os.environ.get("SLURM_NNODES", 1)), int(os.environ.get("SLURM_GPUS_ON_NODE", 4))
gpus = nodes * gpus_per_node

STEP = re.compile(r"\[(.{23})\] INFO : Step (\d+)/(\d+) rank0 \|.*Train Loss Unweighted: ([\d.]+)")
EVENTS_PER_STEP = re.compile(r"events_per_step=(\d+)")


def running():
    try:
        os.kill(launcher_pid, 0)
        return True
    except OSError:
        return False


def follow(path):
    """Yield the lines of a growing file until the training launcher exits."""
    while not path.exists():
        if not running():
            return
        time.sleep(2)
    with open(path) as f:
        while True:
            line = f.readline()
            if line:
                yield line
            elif running():
                time.sleep(1)
            else:
                return


def validation(step):
    """Validation loss and particle-matching accuracy at a step, from the history file of the run."""
    path = exp_dir / "history" / f"step_{step}.json"
    for _ in range(30):  # the history file is written just after the validation log line
        if path.exists():
            valid = json.loads(path.read_text())["valid"]
            return valid["Total_unweighted"], {
                "efficiency": valid["metrics/particle/matching/efficiency"],  # true particles that were reconstructed
                "purity": valid["metrics/particle/matching/purity"],  # reconstructed particles that are real
                "F1": valid["metrics/particle/matching/f1"],
            }
        time.sleep(1)
    return None, {}


print(f"Training on {nodes} nodes x {gpus_per_node} GPUs = {gpus} GPUs")
print(f"Full log: {exp_dir / 'output.log'}", flush=True)

events_per_step = None
completed = False
prev_time = prev_step = None
validated_since_prev = False
losses, step_times, f1_scores = [], [], []

for line in follow(log_file):
    if events_per_step is None and (m := EVENTS_PER_STEP.search(line)):
        events_per_step = int(m.group(1))
        print(f"{events_per_step} events per training step (all GPUs together)\n")
        print(f"{'step':>10} {'train loss':>11} {'s/step':>8} {'events/s':>9}")

    elif m := STEP.search(line):
        now, step, num_steps, loss = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f"), int(m.group(2)), int(m.group(3)), float(m.group(4))
        losses.append((step, loss))
        speed = ""
        if prev_time is not None and not validated_since_prev:  # skip intervals that include a validation
            sec_per_step = (now - prev_time).total_seconds() / (step - prev_step)
            step_times.append(sec_per_step)
            speed = f"{sec_per_step:8.2f} {events_per_step / sec_per_step:9.0f}"
        print(f"{step:>5}/{num_steps:<4} {loss:11.3f} {speed}", flush=True)
        prev_time, prev_step, validated_since_prev = now, step, False

    elif "VALIDATION | Step=" in line:
        validated_since_prev = True
        step = int(re.search(r"Step=(\d+)", line).group(1))
        loss, acc = validation(step)
        if loss is not None:
            f1_scores.append(acc["F1"])
            print(
                f"  -> validation at step {step}: loss {loss:.3f} | particles found {acc['efficiency']:.1%}"
                f" | purity {acc['purity']:.1%} | F1 {acc['F1']:.1%}",
                flush=True,
            )

    elif "Training completed" in line:
        completed = True
        print("\nTraining finished, running the final test ...", flush=True)

if losses:
    sec_per_step = sum(step_times) / len(step_times) if step_times else float("nan")
    print("\n=================== summary ===================")
    print(f"GPUs                : {gpus}")
    print(f"train loss          : {losses[0][1]:.3f} (step {losses[0][0]}) -> {losses[-1][1]:.3f} (step {losses[-1][0]})")
    if f1_scores:
        print(f"validation F1       : {f1_scores[0]:.1%} -> {f1_scores[-1]:.1%}")
    if events_per_step and step_times:
        print(f"time per step       : {sec_per_step:.2f} s")
        print(f"throughput          : {events_per_step / sec_per_step:.0f} events/s ({events_per_step / sec_per_step / gpus:.1f} per GPU)")
    print("===============================================")

if not completed:
    errors = [line.rstrip() for line in open(exp_dir / "output.log", errors="replace") if "Error" in line or "error:" in line]
    print(f"\nTraining FAILED, see {exp_dir / 'output.log'}")
    print("\n".join(errors[-5:]))
