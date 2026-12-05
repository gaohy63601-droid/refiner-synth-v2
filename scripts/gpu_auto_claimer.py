#!/usr/bin/env python3
"""Continuously scan GPUs every 30s; when any unclaimed GPU stays free (>=55GB free, <=5GB used)
for 2 consecutive checks, immediately claim it with 2x VidDub workers (+ VRAM hold) in tmux ghy.
Prioritizes bottleneck category 04_说话改沉默, then 03/05 once 04 reaches quota."""
import subprocess
import time
from pathlib import Path

PY_GEN = "/nvmedata/workspace2/conda_data/envs/diffsynth_fixed/bin/python"
WORKER_VD = "/ssd_data/ghy/mouth_edit_complete/worker_viddub_v2.py"
OUT_ROOT = Path("/ssd_data/ghy/refiner_synth_v2")
PLAN_04 = "/ssd_data/ghy/refiner_synth_v2/plan_viddub_04_prechecked.jsonl"
PLAN_0305 = "/ssd_data/ghy/refiner_synth_v2/plan_si_03_05.jsonl"
LOG_FILE = OUT_ROOT / "gpu_claimer.log"

CLAIMED_GPUS = {2, 3, 5, 6}
FREE_STREAK = {}
NEXT_SHARD_04 = 4   # 0..3 already running on GPU 5 & 6; use num-shards 12 for extra shards
NEXT_SHARD_35 = 1


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def query_gpus():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    res = []
    for ln in out.strip().splitlines():
        parts = [int(x.strip()) for x in ln.split(",")]
        res.append((parts[0], parts[1], parts[2]))
    return res


def count_cat(cat: str) -> int:
    cdir = OUT_ROOT / cat
    if not cdir.exists():
        return 0
    return sum(1 for _ in cdir.glob("*/meta.json"))


def claim_gpu(gpu_id: int):
    global NEXT_SHARD_04, NEXT_SHARD_35
    n04 = count_cat("04_说话改沉默")
    if n04 < 5270:
        # Launch 2x VidDub 04 workers (first holds +30GB VRAM -> total ~60GB visibly occupied)
        s1 = NEXT_SHARD_04 % 12
        s2 = (NEXT_SHARD_04 + 1) % 12
        NEXT_SHARD_04 += 2
        w1 = f"auto04_g{gpu_id}_a"
        w2 = f"auto04_g{gpu_id}_b"
        cmd1 = (
            f"CUDA_VISIBLE_DEVICES={gpu_id} {PY_GEN} {WORKER_VD} "
            f"--plan {PLAN_04} --out-root {OUT_ROOT} --shard-id {s1} --num-shards 12 --hold-vram-gb 30"
        )
        cmd2 = (
            f"CUDA_VISIBLE_DEVICES={gpu_id} {PY_GEN} {WORKER_VD} "
            f"--plan {PLAN_04} --out-root {OUT_ROOT} --shard-id {s2} --num-shards 12"
        )
        subprocess.run(["tmux", "kill-window", "-t", f"ghy:{w1}"], stderr=subprocess.DEVNULL)
        subprocess.run(["tmux", "kill-window", "-t", f"ghy:{w2}"], stderr=subprocess.DEVNULL)
        subprocess.check_call(["tmux", "new-window", "-d", "-t", "ghy", "-n", w1, cmd1])
        subprocess.check_call(["tmux", "new-window", "-d", "-t", "ghy", "-n", w2, cmd2])
        log(f"CLAIMED GPU {gpu_id} -> 2x VidDub 04 ({w1} s{s1}/12 +30GB hold, {w2} s{s2}/12)")
    else:
        s1 = NEXT_SHARD_35 % 8
        s2 = (NEXT_SHARD_35 + 1) % 8
        NEXT_SHARD_35 += 2
        w1 = f"auto35_g{gpu_id}_a"
        w2 = f"auto35_g{gpu_id}_b"
        cmd1 = (
            f"CUDA_VISIBLE_DEVICES={gpu_id} {PY_GEN} {WORKER_VD} "
            f"--plan {PLAN_0305} --out-root {OUT_ROOT} --shard-id {s1} --num-shards 8 --hold-vram-gb 30"
        )
        cmd2 = (
            f"CUDA_VISIBLE_DEVICES={gpu_id} {PY_GEN} {WORKER_VD} "
            f"--plan {PLAN_0305} --out-root {OUT_ROOT} --shard-id {s2} --num-shards 8"
        )
        subprocess.run(["tmux", "kill-window", "-t", f"ghy:{w1}"], stderr=subprocess.DEVNULL)
        subprocess.run(["tmux", "kill-window", "-t", f"ghy:{w2}"], stderr=subprocess.DEVNULL)
        subprocess.check_call(["tmux", "new-window", "-d", "-t", "ghy", "-n", w1, cmd1])
        subprocess.check_call(["tmux", "new-window", "-d", "-t", "ghy", "-n", w2, cmd2])
        log(f"CLAIMED GPU {gpu_id} -> 2x VidDub 03/05 ({w1} s{s1}/8 +30GB hold, {w2} s{s2}/8)")
    CLAIMED_GPUS.add(gpu_id)


def main():
    log(f"Started GPU auto-claimer (already claimed={sorted(CLAIMED_GPUS)}, watching others every 30s)")
    while True:
        try:
            for gid, used, free in query_gpus():
                if gid in CLAIMED_GPUS:
                    continue
                if free >= 55000 and used <= 5000:
                    FREE_STREAK[gid] = FREE_STREAK.get(gid, 0) + 1
                    log(f"GPU {gid} free detected ({used} MiB used, {free} MiB free, streak={FREE_STREAK[gid]}/2)")
                    if FREE_STREAK[gid] >= 2:
                        claim_gpu(gid)
                        FREE_STREAK[gid] = 0
                else:
                    FREE_STREAK[gid] = 0
        except Exception as e:
            log(f"Scan error: {e}")
        time.sleep(30)


if __name__ == "__main__":
    main()
