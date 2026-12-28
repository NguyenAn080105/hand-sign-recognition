"""Summarize ESP32-S3 serial monitor logs for soak testing and fault triage.

Besides crashes, watchdogs and RAM, it reads the soak-test part of the "status:" line that the
firmware prints every 15 s (uptime, camera / model / TFT / web frame rates, inference latency,
longest pause between two results, camera failures, internal heap low-water mark), and can write it
as a time series (--csv) and plot it (--plot) for the report.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import statistics
import sys

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
STATUS_RE = re.compile(
    r"status:\s+accepted_signs=(\d+)\s+audio_underruns=(\d+)\s+"
    r"heap_internal=(\d+)\s+dma_largest=(\d+)\s+heap_psram=(\d+)"
)
FRAME_RE = re.compile(r"capture=(\d+)\s+ms\s+infer=(\d+)\s+ms")
# Soak-test fields appended to the status line (firmware app_core.cc log_status)
PERF_RE = re.compile(r"\|\s+up=(\d+)\s+(.*)$")
KV_RE = re.compile(r"(\w+)=(-?[\d.]+)")
PERF_KEYS = ["cam_fps", "infer_fps", "lcd_fps", "web_fps", "viewers", "infer_ms", "infer_max_ms",
             "gap_max_ms", "cam_fail", "cam_reinit", "heap_internal_min"]
LCD_RE = re.compile(r"([\d.]+) fps; per frame: decode ([\d.]+) ms \+ SPI ([\d.]+) ms")
VIEWER_RE = re.compile(r"video viewer left after (\d+) s, (\d+) frames \(([\d.]+) fps\)")
BOOT_RE = re.compile(r"^rst:0x|ESP-ROM:esp32")
STA_DROP_RE = re.compile(r"STA '.*' (disconnected|unreachable)")
# Soak-test thresholds (see print_soak)
FPS_DROP_MAX_PCT = 10.0      # rate in the last quarter vs the first quarter of the run
HEAP_LEAK_MAX_B_PER_H = 2048  # internal heap decline trend
FATAL_PATTERNS = [
    ("crash", re.compile(r"Guru Meditation Error|Backtrace:|abort\(\) was called|LoadProhibited|StoreProhibited")),
    ("watchdog", re.compile(r"task_wdt|Task watchdog got triggered")),
    ("infer_fail", re.compile(r"inference failed")),
    ("cam_fail", re.compile(r"capture failed|camera reinit|camera link seems lost|WAITING FOR CAMERA")),
    ("eval_fail", re.compile(r"rating log unavailable|state document too long")),
    ("secret_leak", re.compile(r"wifi:\s+\S+\s*/\s*\S+")),
]


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def envelope_slope_per_hour(ts: list[float], ys: list[float], window_s: float = 300.0) -> float:
    """Slope of the per-window maximum, per hour.

    Free heap swings by tens of KB from one sample to the next while WiFi and TCP buffers are
    in flight, which hides or fakes a trend in the raw samples. The highest free value in each
    5-minute window is the heap at rest: a leak shows as that level going down.
    """
    if not ts:
        return 0.0
    buckets: dict[int, tuple[list[float], list[float]]] = {}
    for t, y in zip(ts, ys):
        bt, by = buckets.setdefault(int((t - ts[0]) // window_s), ([], []))
        bt.append(t)
        by.append(y)
    # A window with only a few samples (the ragged end of the run) has no reliable maximum
    full = statistics.median(len(b[0]) for b in buckets.values())
    keys = sorted(k for k, b in buckets.items() if len(b[0]) >= max(3, full / 2))
    if len(keys) < 3:
        return slope_per_hour(ts, ys)
    return slope_per_hour([statistics.fmean(buckets[k][0]) for k in keys], [max(buckets[k][1]) for k in keys])


def slope_per_hour(ts: list[float], ys: list[float]) -> float:
    """Least-squares slope of ys over ts (seconds), per hour; 0 with fewer than 2 distinct times."""
    if len(ts) < 2:
        return 0.0
    mt, my = statistics.fmean(ts), statistics.fmean(ys)
    den = sum((t - mt) ** 2 for t in ts)
    if den == 0:
        return 0.0
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / den * 3600.0


def quarter_drop_pct(values: list[float]) -> float | None:
    """How much lower the last quarter's mean is than the first quarter's (percent), None if too short."""
    q = len(values) // 4
    if q < 2:
        return None
    first, last = statistics.fmean(values[:q]), statistics.fmean(values[-q:])
    if first <= 0:
        return None
    return (first - last) / first * 100.0


def analyze_log_text(text: str) -> dict:
    clean = ANSI_RE.sub("", text)
    lines = clean.splitlines()

    findings: dict[str, list[tuple[int, str]]] = {name: [] for name, _ in FATAL_PATTERNS}
    statuses: list[dict[str, int]] = []
    perf: list[dict[str, float]] = []
    lcd: list[tuple[float, float, float]] = []
    viewers: list[tuple[int, int, float]] = []
    boots = 0
    last_boot_line = -100
    sta_drops = 0
    cap_ms: list[int] = []
    inf_ms: list[int] = []

    for lineno, line in enumerate(lines, 1):
        for name, pat in FATAL_PATTERNS:
            if pat.search(line):
                findings[name].append((lineno, line.strip()[:140]))
        if BOOT_RE.search(line):
            # The ROM prints "ESP-ROM:..." and then "rst:0x..." a line or two later: one boot
            if lineno - last_boot_line > 5:
                boots += 1
            last_boot_line = lineno
        if STA_DROP_RE.search(line):
            sta_drops += 1
        lm = LCD_RE.search(line)
        if lm:
            lcd.append((float(lm.group(1)), float(lm.group(2)), float(lm.group(3))))
        vm = VIEWER_RE.search(line)
        if vm:
            viewers.append((int(vm.group(1)), int(vm.group(2)), float(vm.group(3))))
        m = STATUS_RE.search(line)
        if m:
            statuses.append({
                "accepted": int(m.group(1)),
                "underruns": int(m.group(2)),
                "heap_int": int(m.group(3)),
                "dma": int(m.group(4)),
                "psram": int(m.group(5)),
            })
            pm = PERF_RE.search(line)
            if pm:
                row: dict[str, float] = {"up_s": float(pm.group(1))}
                row.update({k: float(v) for k, v in KV_RE.findall(pm.group(2)) if k in PERF_KEYS})
                row.update({"accepted_signs": statuses[-1]["accepted"], "audio_underruns": statuses[-1]["underruns"],
                            "heap_internal": statuses[-1]["heap_int"], "dma_largest": statuses[-1]["dma"],
                            "heap_psram": statuses[-1]["psram"]})
                perf.append(row)
        fm = FRAME_RE.search(line)
        if fm:
            cap_ms.append(int(fm.group(1)))
            inf_ms.append(int(fm.group(2)))

    critical_issues: list[str] = []
    for key in ("crash", "watchdog", "infer_fail", "secret_leak"):
        if findings[key]:
            critical_issues.append(f"{key}={len(findings[key])}")

    max_underruns = max((s["underruns"] for s in statuses), default=0)
    if max_underruns > 0:
        critical_issues.append(f"audio_underruns={max_underruns}")

    # Uptime going backwards inside one log means the board restarted without the ROM banner showing
    resets = sum(1 for a, b in zip(perf, perf[1:]) if b["up_s"] < a["up_s"])
    reboots = max(0, boots - 1) + resets
    if reboots:
        critical_issues.append(f"reboots={reboots}")

    min_heap_int = min((s["heap_int"] for s in statuses), default=None)
    min_dma = min((s["dma"] for s in statuses), default=None)
    min_psram = min((s["psram"] for s in statuses), default=None)
    heap_drift = (statuses[-1]["heap_int"] - statuses[0]["heap_int"]) if len(statuses) >= 2 else 0
    psram_drift = (statuses[-1]["psram"] - statuses[0]["psram"]) if len(statuses) >= 2 else 0

    return {
        "lines": len(lines),
        "findings": findings,
        "status_count": len(statuses),
        "max_underruns": max_underruns,
        "min_heap_int": min_heap_int,
        "min_dma": min_dma,
        "min_psram": min_psram,
        "heap_drift": heap_drift,
        "psram_drift": psram_drift,
        "frames": len(inf_ms),
        "cap_med": statistics.median(cap_ms) if cap_ms else None,
        "cap_p95": percentile(cap_ms, 95) if cap_ms else None,
        "inf_med": statistics.median(inf_ms) if inf_ms else None,
        "inf_p95": percentile(inf_ms, 95) if inf_ms else None,
        "nn_scratch_safe": bool(min_heap_int is not None and min_dma is not None and min_heap_int >= 96000 and min_dma >= 48000),
        "perf": perf,
        "lcd": lcd,
        "viewers": viewers,
        "reboots": reboots,
        "sta_drops": sta_drops,
        "critical_issues": critical_issues,
        "ok": len(critical_issues) == 0,
    }


def print_report(res: dict, label: str) -> None:
    verdict = "PASS" if res["ok"] else "FAIL"
    print(f"=== SOÁT LOG SERIAL: {label} [{verdict}] ===")
    print(f"Tổng dòng: {res['lines']} | Mẫu status: {res['status_count']} | Mẫu frame: {res['frames']}")
    if res["status_count"] > 0:
        print(
            f"RAM/Audio -> underruns max={res['max_underruns']} | "
            f"heap_int min={res['min_heap_int']} B (trôi {res['heap_drift']:+d} B) | "
            f"dma_largest min={res['min_dma']} B | "
            f"psram min={res['min_psram']} B (trôi {res['psram_drift']:+d} B)"
        )
        scratch_note = "ĐỦ DƯ (có thể thử bật APP_NN_PREFERRED_SCRATCH_BYTES)" if res["nn_scratch_safe"] else "chưa đủ ngưỡng an toàn 96KB/48KB"
        print(f"Độ dư cho ESP-NN scratch nội: {scratch_note}")
    if res["frames"] > 0:
        print(
            f"Tốc độ -> capture: med={res['cap_med']:.0f} ms, p95={res['cap_p95']:.0f} ms | "
            f"infer: med={res['inf_med']:.0f} ms, p95={res['inf_p95']:.0f} ms"
        )
    any_warn = False
    for name, hits in res["findings"].items():
        if hits:
            any_warn = True
            print(f"  [!] {name}: {len(hits)} lần (ví dụ dòng {hits[0][0]}: {hits[0][1]})")
    if not any_warn and res["ok"]:
        print("Không phát hiện crash, watchdog, lỗi camera/infer hay rò mật khẩu.")


def soak_summary(res: dict) -> dict:
    """Frame rates, latency and memory trend over the run, with the soak-test warnings."""
    perf = res["perf"]
    out: dict = {"samples": len(perf), "warnings": []}
    if not perf:
        return out
    ups = [r["up_s"] for r in perf]
    out["duration_s"] = ups[-1] - ups[0] if res["reboots"] == 0 else sum(
        max(0.0, b - a) for a, b in zip(ups, ups[1:]))
    rates = {}
    for key in ("cam_fps", "infer_fps", "lcd_fps", "web_fps"):
        # web_fps only counts while a browser shows the video, lcd_fps only with a display
        vals = [r[key] for r in perf if key in r and (key != "web_fps" or r.get("viewers", 0) > 0)]
        vals = [v for v in vals if v > 0] if key in ("lcd_fps", "web_fps") else vals
        if not vals:
            continue
        drop = quarter_drop_pct(vals)
        rates[key] = {"mean": statistics.fmean(vals), "min": min(vals), "p5": percentile(vals, 5),
                      "max": max(vals), "drop_pct": drop, "n": len(vals)}
        if drop is not None and drop > FPS_DROP_MAX_PCT and key != "web_fps":
            out["warnings"].append(f"{key} giảm {drop:.0f}% (cuối so với đầu)")
    out["rates"] = rates
    lat = [r["infer_ms"] for r in perf if r.get("infer_ms", 0) > 0]
    if lat:
        out["infer_ms_mean"] = statistics.fmean(lat)
        out["infer_ms_p95"] = percentile(lat, 95)
    out["infer_max_ms"] = max((r.get("infer_max_ms", 0) for r in perf), default=0)
    out["gap_max_ms"] = max((r.get("gap_max_ms", 0) for r in perf), default=0)
    out["cam_fail"] = max((r.get("cam_fail", 0) for r in perf), default=0)
    out["cam_reinit"] = max((r.get("cam_reinit", 0) for r in perf), default=0)
    out["heap_internal_min"] = min((r.get("heap_internal_min", r["heap_internal"]) for r in perf), default=0)
    if res["reboots"] == 0 and len(perf) >= 4:
        # Skip the first sample: the first window still holds start-up allocations. Compare like
        # with like: an open video stream holds WiFi/TCP buffers, so take the trend over the
        # samples in the more common state (watching or not) only.
        rows = perf[1:]
        watching = [r for r in rows if r.get("viewers", 0) > 0]
        idle = [r for r in rows if r.get("viewers", 0) <= 0]
        rows = watching if len(watching) >= len(idle) else idle
        out["heap_trend_state"] = "có xem video web" if rows is watching else "không xem video web"
        ts = [r["up_s"] for r in rows]
        out["heap_slope_b_per_h"] = envelope_slope_per_hour(ts, [r["heap_internal"] for r in rows])
        out["psram_slope_b_per_h"] = envelope_slope_per_hour(ts, [r["heap_psram"] for r in rows])
        if out["duration_s"] >= 1800 and out["heap_slope_b_per_h"] < -HEAP_LEAK_MAX_B_PER_H:
            out["warnings"].append(f"heap nội giảm dần {out['heap_slope_b_per_h']:+.0f} B/giờ (nghi rò bộ nhớ)")
    if out["cam_reinit"] > 0:
        out["warnings"].append(f"camera khởi động lại {out['cam_reinit']:.0f} lần")
    if res["sta_drops"] > 0:
        out["warnings"].append(f"WiFi STA mất kết nối {res['sta_drops']} lần")
    return out


def print_soak(res: dict) -> dict:
    sm = soak_summary(res)
    if not sm["samples"]:
        print("(Log không có số liệu soak test: firmware cũ hoặc log quá ngắn, cần dòng status có 'up=')")
        return sm
    h = sm["duration_s"] / 3600.0
    print(f"=== ĐỘ ỔN ĐỊNH / FPS: {sm['samples']} mẫu status, thời gian chạy {h:.2f} giờ, "
          f"khởi động lại {res['reboots']} lần ===")
    names = {"cam_fps": "Camera", "infer_fps": "Mô hình", "lcd_fps": "TFT", "web_fps": "Web (mỗi trình duyệt)"}
    print(f"  {'Luồng (khung/giây)':<22}{'TB':>7}{'min':>7}{'p5':>7}{'max':>7}{'1/4 cuối so với 1/4 đầu':>26}")
    for key, r in sm["rates"].items():
        drop = "-" if r["drop_pct"] is None else f"{-r['drop_pct']:+.1f}%"
        print(f"  {names[key]:<22}{r['mean']:>7.1f}{r['min']:>7.1f}{r['p5']:>7.1f}{r['max']:>7.1f}{drop:>26}")
    if "infer_ms_mean" in sm:
        print(f"  Suy luận: TB {sm['infer_ms_mean']:.1f} ms, p95 {sm['infer_ms_p95']:.1f} ms, "
              f"lâu nhất {sm['infer_max_ms']:.0f} ms | khoảng dừng dài nhất giữa 2 kết quả {sm['gap_max_ms']:.0f} ms")
    if res["lcd"]:
        dec = statistics.fmean(x[1] for x in res["lcd"])
        spi = statistics.fmean(x[2] for x in res["lcd"])
        print(f"  TFT mỗi khung: giải mã {dec:.1f} ms + SPI {spi:.1f} ms = {dec + spi:.1f} ms "
              f"(trần ~{1000.0 / (dec + spi):.0f} fps)")
    if res["viewers"]:
        print("  Phiên xem video web: " + ", ".join(f"{s} s/{fps:.1f} fps" for s, _, fps in res["viewers"][:8])
              + (" ..." if len(res["viewers"]) > 8 else ""))
    print(f"  Camera: {sm['cam_fail']:.0f} lần chụp lỗi, {sm['cam_reinit']:.0f} lần khởi động lại | "
          f"WiFi STA mất kết nối {res['sta_drops']} lần")
    line = f"  Heap nội thấp nhất từ lúc khởi động: {sm['heap_internal_min']:.0f} B"
    if "heap_slope_b_per_h" in sm and sm.get("duration_s", 0) >= 1800:
        line += (f" | xu hướng lúc nghỉ (max mỗi 5 phút, khi {sm['heap_trend_state']}): heap nội "
                 f"{sm['heap_slope_b_per_h']:+.0f} B/giờ, PSRAM {sm['psram_slope_b_per_h']:+.0f} B/giờ")
    elif "heap_slope_b_per_h" in sm:
        line += " | chạy dưới 30 phút nên không đánh giá xu hướng rò RAM"
    print(line)
    if sm["warnings"]:
        for w in sm["warnings"]:
            print(f"  [!] {w}")
    else:
        print("  Không thấy FPS tụt dần, rò bộ nhớ, camera hay WiFi rớt.")
    return sm


def write_csv(res: dict, path: Path) -> None:
    cols = ["up_s", *PERF_KEYS, "heap_internal", "dma_largest", "heap_psram", "accepted_signs", "audio_underruns"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["up_min", *cols])
        for r in res["perf"]:
            w.writerow([f"{r['up_s'] / 60:.2f}", *[("" if c not in r else (int(r[c]) if float(r[c]).is_integer() else r[c]))
                                                  for c in cols]])
    print(f"Đã ghi chuỗi thời gian: {path}")


def write_plot(res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Không có matplotlib, bỏ qua --plot (pip install matplotlib)")
        return False
    perf = res["perf"]
    t = [r["up_s"] / 3600.0 for r in perf]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for key, label in (("cam_fps", "Camera"), ("infer_fps", "Mô hình"), ("lcd_fps", "TFT"), ("web_fps", "Web")):
        if any(r.get(key, 0) > 0 for r in perf):
            # gaps instead of zeros while no browser shows the video (web) or no frame reaches the TFT
            gap = (lambda r: r.get("viewers", 0) <= 0) if key == "web_fps" else (lambda r: False)
            a1.plot(t, [float("nan") if gap(r) else r.get(key, 0) for r in perf], label=label, lw=1.2)
    a1.set_ylabel("khung / giây")
    a1.set_ylim(bottom=0)
    a1.legend(loc="lower right", ncol=4, fontsize=8)
    a1.grid(alpha=0.3)
    a2.plot(t, [r["heap_internal"] / 1024 for r in perf], label="Heap nội (KB)", lw=1.2)
    a2.plot(t, [r.get("heap_internal_min", r["heap_internal"]) / 1024 for r in perf], label="Heap nội thấp nhất (KB)",
            lw=1.0, ls="--")
    a2.set_ylabel("KB")
    a2.set_xlabel("thời gian chạy (giờ)")
    a2.legend(loc="lower right", fontsize=8)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Đã vẽ biểu đồ: {path}")
    return True


def run_self_test() -> None:
    good = "\n".join([
        "\x1b[0;32mI (1200) app_core: frame: raw=A 90% B 5% C 1% | mode TELEX -> top1=A 90% top2=B 5% | capture=18 ms infer=54 ms\x1b[0m",
        "I (1400) app_core: frame: raw=A 91% B 4% C 1% | mode TELEX -> top1=A 91% top2=B 4% | capture=20 ms infer=56 ms",
        "I (15000) app_core: status: accepted_signs=3 audio_underruns=0 heap_internal=132000 dma_largest=65536 heap_psram=6200000",
        "I (30000) app_core: status: accepted_signs=8 audio_underruns=0 heap_internal=131800 dma_largest=65536 heap_psram=6200000",
    ])
    r1 = analyze_log_text(good)
    assert r1["ok"] and r1["nn_scratch_safe"] and r1["frames"] == 2 and r1["inf_med"] == 55.0

    bad = "\n".join([
        "E (5000) app_core: inference failed (consecutive failures=1)",
        "Guru Meditation Error: Core  1 panic'ed (LoadProhibited).",
        "I (15000) app_core: status: accepted_signs=1 audio_underruns=2 heap_internal=50000 dma_largest=16000 heap_psram=6000000",
    ])
    r2 = analyze_log_text(bad)
    assert not r2["ok"] and not r2["nn_scratch_safe"]
    assert r2["max_underruns"] == 2 and len(r2["findings"]["crash"]) == 1

    def status(up: int, heap: int, infer: float, lcd: float = 12.0, viewers: int = 1) -> str:
        return (f"I ({up * 1000}) app_core: status: accepted_signs=1 audio_underruns=0 heap_internal={heap} "
                f"dma_largest=65536 heap_psram=6200000 | up={up} cam_fps=22.0 infer_fps={infer:.1f} "
                f"lcd_fps={lcd:.1f} web_fps=18.5 viewers={viewers} infer_ms=150.2 infer_max_ms=190 "
                f"gap_max_ms=420 cam_fail=0 cam_reinit=0 heap_internal_min=120000")
    steady = "\n".join([status(15 * i, 130000, 5.0) for i in range(1, 241)] +
                       ["I (20000) lcd_view: 12.1 fps; per frame: decode 50.0 ms + SPI 30.0 ms = 80.0 ms (display limit ~12 fps)"])
    r3 = analyze_log_text(steady)
    s3 = soak_summary(r3)
    assert r3["ok"] and len(r3["perf"]) == 240 and r3["reboots"] == 0 and not s3["warnings"], s3["warnings"]
    assert abs(s3["rates"]["infer_fps"]["mean"] - 5.0) < 1e-6 and s3["duration_s"] == 15 * 239
    assert r3["lcd"] == [(12.1, 50.0, 30.0)]

    # Infer rate sliding from 5 to 3.5 and heap leaking 10 KB/h over 1 h, then a reboot
    worse = [status(15 * i, 130000 - 10240 * (15 * i) // 3600, 5.0 - 1.5 * i / 240) for i in range(1, 241)]
    r4 = analyze_log_text("\n".join(worse))
    s4 = soak_summary(r4)
    assert any("infer_fps" in w for w in s4["warnings"]) and any("heap" in w for w in s4["warnings"]), s4["warnings"]
    r5 = analyze_log_text("\n".join(worse + ["ESP-ROM:esp32s3-20210327", status(15, 130000, 5.0)]))
    assert r5["reboots"] == 1 and not r5["ok"]
    # A normal boot: "ESP-ROM" and "rst:0x" lines of the same boot count once
    r6 = analyze_log_text("\n".join(["ESP-ROM:esp32s3-20210327", "Build:Mar 27 2021",
                                      "rst:0x1 (POWERON),boot:0x2a (SPI_FAST_FLASH_BOOT)"] + worse[:8]))
    assert r6["reboots"] == 0, r6["reboots"]
    print("check_serial_log.py self-test passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_file", nargs="?", type=Path, help="Đường dẫn file log serial")
    ap.add_argument("--self-test", action="store_true", help="Chạy kiểm thử tự động nội bộ")
    ap.add_argument("--csv", nargs="?", const="", default=None, metavar="FILE",
                    help="Ghi chuỗi thời gian FPS/RAM ra CSV (mặc định: <log>_soak.csv)")
    ap.add_argument("--plot", nargs="?", const="", default=None, metavar="FILE",
                    help="Vẽ biểu đồ FPS và heap theo thời gian ra PNG (mặc định: <log>_soak.png, cần matplotlib)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.log_file or not args.log_file.exists():
        ap.error("Cần truyền đường dẫn file log hợp lệ (hoặc dùng --self-test).")

    text = args.log_file.read_text(encoding="utf-8", errors="replace")
    res = analyze_log_text(text)
    print_report(res, args.log_file.name)
    print_soak(res)
    if res["perf"]:
        stem = args.log_file.with_name(args.log_file.stem + "_soak")
        if args.csv is not None:
            write_csv(res, Path(args.csv) if args.csv else stem.with_suffix(".csv"))
        if args.plot is not None:
            write_plot(res, Path(args.plot) if args.plot else stem.with_suffix(".png"))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
