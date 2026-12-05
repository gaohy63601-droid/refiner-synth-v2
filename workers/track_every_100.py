#!/usr/bin/env python3
"""Record wall-clock time spent for every 500 completed clips in all_stacked/."""
import os
import time
from collections import Counter
from pathlib import Path

OUT_ROOT = Path(os.environ.get("OUT_ROOT", "./refiner_synth_v2_out"))
STACK_DIR = OUT_ROOT / "all_stacked"
LOG_FILE = OUT_ROOT / "speed_per_500.log"
TOTAL_TARGET = 34578
STEP = 500


def fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}小时{m:02d}分{s:02d}秒"
    return f"{m}分{s:02d}秒"


def fmt_eta(hours: float) -> str:
    total_min = max(0, int(round(hours * 60)))
    h, m = divmod(total_min, 60)
    return f"{h}小时{m:02d}分"


def count_stacked():
    cats = Counter()
    total = 0
    if not STACK_DIR.exists():
        return 0, cats
    with os.scandir(STACK_DIR) as it:
        for entry in it:
            if not entry.name.endswith(".mp4"):
                continue
            total += 1
            name = entry.name
            if len(name) >= 3 and name[:2] in ("01", "02", "03", "04", "05", "06", "07") and name[2] == "_":
                cats[name[:2]] += 1
            elif "_表情退化.mp4" in name or ("改" in name and not any(x in name for x in ("说话改说不同的话", "说话改不同", "沉默改说话", "说话改沉默", "微笑改说话", "微笑改沉默"))):
                cats["01"] += 1
            elif "_说话改说不同的话.mp4" in name or "_说话改不同_" in name:
                cats["02"] += 1
            elif "_沉默改说话" in name:
                cats["03"] += 1
            elif "_说话改沉默" in name:
                cats["04"] += 1
            elif "_微笑改说话" in name:
                cats["05"] += 1
            elif "_微笑改沉默" in name:
                cats["06"] += 1
            elif "_口型错位" in name or "_错位" in name:
                cats["07"] += 1
    return total, cats


def main():
    t_start = time.time()
    n0, cats0 = count_stacked()
    next_milestone = ((n0 // STEP) + 1) * STEP
    last_t = t_start
    last_n = n0

    cat_str0 = " ".join(f"{k}:{cats0[k]}" for k in ("01", "02", "03", "04", "05", "06", "07"))
    header = (
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"开始监控 (每{STEP}条记录一次 | 当前={n0}/{TOTAL_TARGET} | 下次记录={next_milestone}) | {cat_str0}"
    )
    print(header, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(header + "\n")

    while True:
        time.sleep(5)
        n, cats = count_stacked()
        now = time.time()
        while n >= next_milestone:
            dt = now - last_t
            dn = max(1, n - last_n)
            dt_per_step = dt * (STEP / dn)
            inst_rate = 3600.0 * dn / max(1e-3, dt)
            total_dt = now - t_start
            avg_rate = 3600.0 * max(1, n - n0) / max(1e-3, total_dt)
            rem_h = max(0, TOTAL_TARGET - n) / max(1e-3, avg_rate)
            cat_str = " ".join(f"{k}:{cats[k]}" for k in ("01", "02", "03", "04", "05", "06", "07"))

            if dn < STEP:
                speed_str = f"本段+{dn}条耗时 {fmt_duration(dt)} (折合每{STEP}条 {fmt_duration(dt_per_step)})"
            else:
                speed_str = f"每{STEP}条耗时 {fmt_duration(dt_per_step)}"

            line = (
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"进度 {n:5d}/{TOTAL_TARGET} (节点{next_milestone}) | "
                f"{speed_str} | "
                f"速度 {inst_rate:5.0f}条/小时 (均 {avg_rate:5.0f}条/小时) | "
                f"预计剩余 {fmt_eta(rem_h)} | {cat_str}"
            )
            print(line, flush=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            last_t = now
            last_n = n
            next_milestone += STEP
        if n >= TOTAL_TARGET:
            done_msg = (
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"全部 {TOTAL_TARGET} 条完成，总耗时 {fmt_duration(time.time() - t_start)}"
            )
            print(done_msg, flush=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(done_msg + "\n")
            break


if __name__ == "__main__":
    main()
