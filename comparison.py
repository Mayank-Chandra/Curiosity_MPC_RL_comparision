from __future__ import annotations

import csv
import math
import re
import time
from pathlib import Path

import numpy as np


def _infer_goal_tag(name: str) -> str:
    m = re.search(r"rl_ppo_([0-9p]+m?[0-9p]*_[0-9p]+m?[0-9p]*)_", name)
    if m:
        return m.group(1)
    return "unspecified"


def _summarize_csv(path: Path, controller: str) -> dict[str, object] | None:
    rows: list[list[float]] = []
    headers: list[str] = []
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        for r in reader:
            if not r:
                continue
            try:
                vals = [float(x) for x in r]
            except ValueError:
                continue
            if len(vals) >= 11:
                rows.append(vals)

    if not rows:
        return None

    arr = np.asarray(rows, dtype=np.float64)
    t_sec = arr[:, 0]
    x, y = arr[:, 1], arr[:, 2]
    roll_deg = arr[:, 4]
    pitch_deg = arr[:, 5]
    dist_goal = arr[:, 6]
    v_cmd = arr[:, 7]
    delta_cmd = arr[:, 8]
    tilt_scale = arr[:, 9]
    solve_ms = arr[:, 10]
    exitflag = arr[:, 11] if arr.shape[1] > 11 else np.zeros_like(t_sec)

    path_len = float(np.sum(np.hypot(np.diff(x), np.diff(y)))) if len(x) > 1 else 0.0
    peak_roll = float(np.max(np.abs(roll_deg)))
    peak_pitch = float(np.max(np.abs(pitch_deg)))
    peak_tilt = max(peak_roll, peak_pitch)
    derate_steps = int(np.sum(tilt_scale < 0.999))

    v_jerk_rms = float(np.sqrt(np.mean(np.diff(v_cmd) ** 2))) if len(v_cmd) > 1 else 0.0
    d_jerk_rms = float(np.sqrt(np.mean(np.diff(delta_cmd) ** 2))) if len(delta_cmd) > 1 else 0.0

    duration_s = float(t_sec[-1] - t_sec[0]) if len(t_sec) > 1 else 0.0
    final_dist = float(dist_goal[-1])
    reached = bool(final_dist <= 0.25 or np.any(exitflag >= 1.0))

    return {
        "controller": controller,
        "file": path.name,
        "goal_tag": _infer_goal_tag(path.name) if controller == "PPO" else "see_mat/script",
        "rows": len(rows),
        "dur_s": duration_s,
        "path_m": path_len,
        "final_dist_m": final_dist,
        "reached": reached,
        "peak_roll_deg": peak_roll,
        "peak_pitch_deg": peak_pitch,
        "peak_tilt_deg": peak_tilt,
        "derate_steps": derate_steps,
        "ms_mean": float(np.mean(solve_ms)),
        "ms_p95": float(np.percentile(solve_ms, 95)),
        "v_jerk": v_jerk_rms,
        "d_jerk": d_jerk_rms,
    }


def _print_table(records: list[dict[str, object]]) -> None:
    cols = [
        ("ctrl", "controller", 4),
        ("file", "file", 36),
        ("rows", "rows", 4),
        ("final_d", "final_dist_m", 7),
        ("ok", "reached", 3),
        ("tilt", "peak_tilt_deg", 6),
        ("der", "derate_steps", 3),
        ("ms_avg", "ms_mean", 6),
        ("ms_p95", "ms_p95", 6),
        ("v_jrk", "v_jerk", 6),
        ("d_jrk", "d_jerk", 6),
    ]
    header = " | ".join(title.ljust(w) for title, _, w in cols)
    print(header)
    print("-" * len(header))
    for rec in records:
        parts = []
        for _, key, w in cols:
            val = rec[key]
            if isinstance(val, bool):
                s = "Y" if val else "N"
            elif isinstance(val, int):
                s = f"{val:d}"
            elif isinstance(val, float):
                s = f"{val:.2f}" if key != "final_dist_m" else f"{val:.3f}"
            else:
                s = str(val)[:w]
            parts.append(s.ljust(w))
        print(" | ".join(parts))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    log_dir = repo_root / "benchmarks" / "logs"
    report_dir = repo_root / "benchmarks" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    mpc_files = sorted(log_dir.glob("mpc_*.csv"))
    rl_files = sorted(log_dir.glob("rl_ppo_*.csv"))

    records: list[dict[str, object]] = []
    for p in mpc_files:
        rec = _summarize_csv(p, "MPC")
        if rec:
            records.append(rec)
    for p in rl_files:
        rec = _summarize_csv(p, "PPO")
        if rec:
            records.append(rec)

    if not records:
        print(f"No MPC/RL CSV logs found in {log_dir}")
        return

    _print_table(records)

    out_csv = report_dir / f"mpc_vs_rl_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nSaved report -> {out_csv}")


if __name__ == "__main__":
    main()