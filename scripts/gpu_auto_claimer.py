#!/usr/bin/env python3
"""Unified GPU auto-claimer & finished-category failover supervisor (runs every 30s).

1. Scans unclaimed GPUs (0, 1, 4, 7); if free (>=55GB free, <=5GB used) for 2 consecutive
   checks, claims it with 2x VidDub workers (+30GB VRAM hold) for the biggest remaining bottleneck.
2. Monitors active VidDub/PR tmux windows; whenever a category finishes its quota (or its worker
   exits while other categories of the same engine still have gaps), immediately reassigns that
   GPU slot to the highest-gap unfinished category so zero GPU capacity goes idle.
"""
import subprocess
import time
from pathlib import Path

PY_GEN = "/nvmedata/workspace2/conda_data/envs/diffsynth_fixed/bin/python"
WORKER_VD = "/ssd_data/ghy/mouth_edit_complete/worker_viddub_v2.py"
WORKER_PR = "/ssd_data/ghy/mouth_edit_complete/worker_pr_v2.py"
OUT_ROOT = Path("/ssd_data/ghy/refiner_synth_v2")
LOG_FILE = OUT_ROOT / "gpu_claimer.log"

PLANS = {
    "02": "/ssd_data/ghy/refiner_synth_v2/plan_viddub_02.jsonl",
    "04": "/ssd_data/ghy/refiner_synth_v2/plan_viddub_04_prechecked.jsonl",
    "0305": "/ssd_data/ghy/refiner_synth_v2/plan_si_03_05.jsonl",
    "0107": "/ssd_data/ghy/refiner_synth_v2/plan_pr_0107.jsonl",
    "06": "/ssd_data/ghy/refiner_synth_v2/plan_si_06.jsonl",
}

QUOTAS = {
    "01_表情退化": 5300,
    "02_说话改说不同的话": 7358,
    "03_沉默改说话": 4500,
    "04_说话改沉默": 5270,
    "05_微笑改说话": 4500,
    "06_微笑改沉默": 4500,
    "07_口型时间错位": 3150,
}

# Fixed worker slots we watch for completion/failover: (window_name, gpu_id, engine, initial_group, hold_gb)
MANAGED_SLOTS = [
    ("vd_1", 2, "viddub", "02", 0),
    ("vd_2", 2, "viddub", "02", 0),
    ("vd35_0", 3, "viddub", "0305", 0),
    ("vd35_1", 3, "viddub", "0305", 0),
    ("vd04_0", 5, "viddub", "04", 0),
    ("vd04_1", 5, "viddub", "04", 0),
    ("vd04_2", 6, "viddub", "04", 0),
    ("vd04_3", 6, "viddub", "04", 0),
    ("pr06_0", 2, "pr", "06", 0),
    ("pr06_1", 3, "pr", "06", 0),
    ("pr_2a", 2, "pr", "0107", 28),
    ("pr_2b", 2, "pr", "0107", 0),
    ("pr_3a", 3, "pr", "0107", 28),
    ("pr_3b", 3, "pr", "0107", 0),
    ("pr_4", 5, "pr", "0107", 0),
    ("pr_5h", 5, "pr", "0107", 18),
    ("pr_5", 6, "pr", "0107", 0),
    ("pr_6h", 6, "pr", "0107", 18),
]

CLAIMED_GPUS = {2, 3, 5, 6}
FREE_STREAK = {}
SLOT_GROUP = {w: grp for w, _, _, grp, _ in MANAGED_SLOTS}
SHARD_COUNTER = 10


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
    return [tuple(int(x.strip()) for x in ln.split(",")) for ln in out.strip().splitlines()]


def live_tmux_windows():
    out = subprocess.check_output(["tmux", "list-windows", "-t", "ghy", "-F", "#{window_name}"], text=True)
    return set(out.strip().splitlines())


def valid_counts():
    counts = {}
    for cat in QUOTAS:
        cdir = OUT_ROOT / cat
        if not cdir.exists():
            counts[cat] = 0
            continue
        counts[cat] = sum(1 for m in cdir.glob("*/meta.json") if not (m.parent / "mesh_rejected.txt").exists())
    return counts


def group_gap(grp: str, counts: dict) -> int:
    if grp == "02":
        return max(0, QUOTAS["02_说话改说不同的话"] - counts["02_说话改说不同的话"])
    if grp == "04":
        return max(0, QUOTAS["04_说话改沉默"] - counts["04_说话改沉默"])
    if grp == "0305":
        return max(0, QUOTAS["03_沉默改说话"] - counts["03_沉默改说话"]) + max(0, QUOTAS["05_微笑改说话"] - counts["05_微笑改说话"])
    if grp == "0107":
        return max(0, QUOTAS["01_表情退化"] - counts["01_表情退化"]) + max(0, QUOTAS["07_口型时间错位"] - counts["07_口型时间错位"])
    if grp == "06":
        return max(0, QUOTAS["06_微笑改沉默"] - counts["06_微笑改沉默"])
    return 0


def best_unfinished_group(engine: str, counts: dict):
    if engine == "viddub":
        # Prioritize 04 (slowest due to 25% pass rate), then 0305, then 02
        cands = [("04", group_gap("04", counts) * 3), ("0305", group_gap("0305", counts)), ("02", group_gap("02", counts))]
    else:
        cands = [("06", group_gap("06", counts)), ("0107", group_gap("0107", counts))]
    cands = [(g, w) for g, w in cands if w > 0]
    if not cands:
        return None
    cands.sort(key=lambda x: -x[1])
    return cands[0][0]


def launch_slot(win: str, gpu_id: int, engine: str, grp: str, hold_gb: int):
    global SHARD_COUNTER
    sid = SHARD_COUNTER % 16
    SHARD_COUNTER += 1
    script = WORKER_VD if engine == "viddub" else WORKER_PR
    plan = PLANS[grp]
    hold_arg = f" --hold-vram-gb {hold_gb}" if hold_gb > 0 else ""
    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu_id} {PY_GEN} {script} "
        f"--plan {plan} --out-root {OUT_ROOT} --shard-id {sid} --num-shards 16{hold_arg}"
    )
    subprocess.run(["tmux", "kill-window", "-t", f"ghy:{win}"], stderr=subprocess.DEVNULL)
    subprocess.check_call(["tmux", "new-window", "-d", "-t", "ghy", "-n", win, cmd])
    SLOT_GROUP[win] = grp
    log(f"ASSIGNED {win} (GPU {gpu_id}) -> {engine}/{grp} (shard {sid}/16, hold={hold_gb}GB)")


def claim_gpu(gpu_id: int, counts: dict):
    grp = best_unfinished_group("viddub", counts)
    if not grp:
        return
    w1, w2 = f"auto_g{gpu_id}_a", f"auto_g{gpu_id}_b"
    MANAGED_SLOTS.append((w1, gpu_id, "viddub", grp, 30))
    MANAGED_SLOTS.append((w2, gpu_id, "viddub", grp, 0))
    launch_slot(w1, gpu_id, "viddub", grp, 30)
    launch_slot(w2, gpu_id, "viddub", grp, 0)
    CLAIMED_GPUS.add(gpu_id)
    log(f"CLAIMED NEW GPU {gpu_id} -> 2x VidDub/{grp} (+30GB hold)")


def main():
    log(f"Started GPU claimer + category failover supervisor (claimed={sorted(CLAIMED_GPUS)})")
    while True:
        try:
            counts = valid_counts()
            live_wins = live_tmux_windows()

            # 1. Auto-claim newly freed GPUs
            for gid, used, free in query_gpus():
                if gid in CLAIMED_GPUS:
                    continue
                if free >= 55000 and used <= 5000:
                    FREE_STREAK[gid] = FREE_STREAK.get(gid, 0) + 1
                    log(f"GPU {gid} free ({used} MiB used, {free} MiB free, streak={FREE_STREAK[gid]}/2)")
                    if FREE_STREAK[gid] >= 2:
                        claim_gpu(gid, counts)
                        FREE_STREAK[gid] = 0
                else:
                    FREE_STREAK[gid] = 0

            # 2. Reassign any slot whose category finished OR whose tmux window exited while work remains
            for win, gid, engine, _, hold_gb in list(MANAGED_SLOTS):
                cur_grp = SLOT_GROUP.get(win)
                cur_gap = group_gap(cur_grp, counts) if cur_grp else 0
                if cur_gap == 0 or (win not in live_wins):
                    nxt = best_unfinished_group(engine, counts)
                    if nxt and (nxt != cur_grp or win not in live_wins):
                        reason = f"{cur_grp} quota reached" if cur_gap == 0 else "window exited"
                        log(f"FAILOVER {win} (GPU {gid}, {reason}) -> switching to {nxt}")
                        launch_slot(win, gid, engine, nxt, hold_gb)
        except Exception as e:
            log(f"Supervisor error: {e}")
        time.sleep(30)


if __name__ == "__main__":
    main()
