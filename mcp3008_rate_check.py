#!/usr/bin/env python3
"""
mcp3008_rate_check.py — Measure the real data rates of the MCP3008 pipeline.

It measures, WITHOUT changing any configuration on the robot:

  1. ADC sampling rate        — the MCP3008's sampling ceiling. UNLIKE the ADS1115,
                                the MCP3008 has NO internal conversion-rate register:
                                it is an on-demand SAR ADC where every SPI frame
                                triggers exactly one conversion. The "sampling rate"
                                is therefore the ceiling set by the SPI clock, read
                                live from the spidev driver (max_speed_hz) and divided
                                by the 24 SCLK cycles in one 3-byte read frame.
  2. Rate of data on SPI bus  — the actual rate conversions are clocked out on the
                                SPI bus, measured by performing single-ended channel
                                reads ourselves (each read == one conversion).
  3. Rate read by viam server — how fast `get_readings()` on the `mcp3008` sensor
                                returns, plus the actual values it returns.

Outputs (into --out-dir):
  adc_direct.csv     raw per-read SPI samples (channel + raw count + voltage)
  viam_readings.csv  every get_readings() response with values + latency
  rates_summary.txt  computed rates for all three measurement points
  adc_rates.png      timeline plots + binned-rate plots

NOTE on observing the MCP3008 vs the ADS1115:
  The ADS1115 runs continuously, so the ADS script could *passively* watch the
  module's conversions by decoding the chip's CONFIG register. The MCP3008 has no
  such shared state — it only converts when something clocks it over SPI. So the
  "direct" measurement here is this script ACTIVELY clocking its own conversions;
  it measures the achievable SPI conversion rate, not the module's traffic.

NOTE on the observer effect: in --concurrent mode (default) this script drives the
SPI bus at the same time the viam module is using it. SPI is point-to-point, but the
kernel serializes each SPI_IOC_MESSAGE ioctl, so every 3-byte conversion frame is
atomic and will not be corrupted; our reads only add bus contention and can slow the
module slightly. Use --sequential to measure each pipeline without perturbing the
other (viam phase first, then a standalone SPI phase).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Viam credentials (from the machine this measures)
# ─────────────────────────────────────────────────────────────────────────────
ROBOT_ADDRESS = "load-main.wq62uwmtyu.viam.cloud"
API_KEY       = "gdwcfceev9hfqe7ab7z1xlm2jhoaecve"
API_KEY_ID    = "44ca3913-a9a0-4c14-a032-02239dc654fc"
VIAM_SENSOR   = "mcp3008-adc"

# ─────────────────────────────────────────────────────────────────────────────
# MCP3008 SPI decoding (read-only — we never reconfigure the chip)
# ─────────────────────────────────────────────────────────────────────────────
ADC_MAX           = 1023.0   # 10-bit ADC: 2^10 - 1
DEFAULT_VREF      = 3.3      # Volts
CLOCKS_PER_FRAME  = 24       # one single-ended read = 3 bytes = 24 SCLK cycles
# (the datasheet conversion itself needs ~18 clocks; spidev always clocks the full
#  3-byte frame, so 24 is the real per-conversion cost on the bus)


def read_channel_spi(spi, channel: int) -> int:
    """
    Return the 10-bit ADC value (0–1023) for a single-ended channel (0–7).

    SPI transaction (3 bytes), identical framing to the viam module:
      Byte 0: 0x01             — start bit
      Byte 1: 0x80 | (ch << 4) — single-ended mode + channel select
      Byte 2: 0x00             — don't care; clocks out the result
    Response: byte1[1:0] = ADC[9:8],  byte2 = ADC[7:0]
    """
    resp = spi.xfer2([0x01, 0x80 | (channel << 4), 0x00])
    return ((resp[1] & 0x03) << 8) | resp[2]


def spi_ceiling_sps(clock_hz: float) -> float:
    """Max conversions/s achievable at a given SPI clock (one 24-clock frame each)."""
    return clock_hz / CLOCKS_PER_FRAME if clock_hz else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Direct SPI sampler (runs in a background thread)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DirectSampler:
    bus: int
    device: int
    channels: list           # channels to cycle through, one conversion per loop
    vref: float
    max_speed_hz: int
    t0: float
    deadline: float
    poll_hz: float = 0.0          # 0 => as fast as possible
    samples: list = field(default_factory=list)   # rows for CSV
    clock_hz: float | None = None   # actual SPI clock the driver reports
    error: str | None = None

    def run(self):
        try:
            import spidev
        except ImportError as e:
            self.error = f"spidev not available: {e}"
            return
        period = (1.0 / self.poll_hz) if self.poll_hz > 0 else 0.0
        spi = spidev.SpiDev()
        try:
            spi.open(self.bus, self.device)
            spi.max_speed_hz = self.max_speed_hz
            spi.mode = 0b00
            # Read the clock back: this is the rate the driver actually clamped to.
            self.clock_hz = float(spi.max_speed_hz)
            ch_idx = 0
            n_ch = len(self.channels)
            while time.perf_counter() < self.deadline:
                loop_start = time.perf_counter()
                channel = self.channels[ch_idx % n_ch]
                ch_idx += 1
                try:
                    raw = read_channel_spi(spi, channel)
                except OSError as e:
                    # bus busy / contention — record and continue
                    self.samples.append((round(loop_start - self.t0, 6),
                                         channel, None, None, 0, str(e)))
                    continue
                voltage = round((raw / ADC_MAX) * self.vref, 6)
                self.samples.append((
                    round(loop_start - self.t0, 6),  # t_s
                    channel,                          # channel read
                    raw,                              # raw count (0–1023)
                    voltage,                          # calculated voltage
                    1,                                # new-conversion event (always)
                ))
                if period:
                    sleep_for = period - (time.perf_counter() - loop_start)
                    if sleep_for > 0:
                        time.sleep(sleep_for)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            try:
                spi.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Viam server poller (async)
# ─────────────────────────────────────────────────────────────────────────────
async def poll_viam(t0: float, deadline: float):
    """Poll get_readings() as fast as possible until deadline. Returns (rows, channels, error)."""
    try:
        from viam.robot.client import RobotClient
        from viam.components.sensor import Sensor
    except ImportError as e:
        return [], [], f"viam sdk not available: {e}"

    opts = RobotClient.Options.with_api_key(api_key=API_KEY, api_key_id=API_KEY_ID)
    try:
        robot = await RobotClient.at_address(ROBOT_ADDRESS, opts)
    except Exception as e:  # noqa: BLE001
        return [], [], f"connect failed: {type(e).__name__}: {e}"

    rows = []
    channels: set[int] = set()
    err = None
    try:
        sensor = Sensor.from_robot(robot, VIAM_SENSOR)
        idx = 0
        while time.perf_counter() < deadline:
            call_start = time.perf_counter()
            try:
                readings = await sensor.get_readings()
                latency = time.perf_counter() - call_start
                row = {"t_s": round(call_start - t0, 6),
                       "call_index": idx,
                       "latency_s": round(latency, 6)}
                for k, v in readings.items():
                    row[k] = v
                    if k.endswith("_voltage"):
                        try:
                            channels.add(int(k.split("_")[1]))
                        except (IndexError, ValueError):
                            pass
                rows.append(row)
                idx += 1
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                rows.append({"t_s": round(call_start - t0, 6),
                             "call_index": idx, "latency_s": None, "error": err})
                idx += 1
                await asyncio.sleep(0.05)
    finally:
        await robot.close()
    return rows, sorted(channels), err


# ─────────────────────────────────────────────────────────────────────────────
# Rate computations
# ─────────────────────────────────────────────────────────────────────────────
def span(times: list[float]) -> float:
    return (max(times) - min(times)) if len(times) >= 2 else 0.0


def summarize_direct(samples: list, clock_hz: float | None) -> dict:
    valid = [s for s in samples if s[2] is not None]
    times = [s[0] for s in valid]
    dur = span(times)
    n_reads = len(valid)
    new_events = [s for s in valid if s[4] == 1]
    # per-channel conversion counts
    per_ch: dict[int, int] = {}
    for s in new_events:
        per_ch[s[1]] = per_ch.get(s[1], 0) + 1
    ch_seen = sorted({s[1] for s in valid})
    return {
        "duration_s": dur,
        "n_reads": n_reads,
        "spi_read_rate_hz": (n_reads / dur) if dur else 0.0,
        "n_conversions": len(new_events),
        "conversion_rate_hz": (len(new_events) / dur) if dur else 0.0,
        "per_channel_rate_hz": {ch: (c / dur if dur else 0.0) for ch, c in sorted(per_ch.items())},
        "channels": ch_seen,
        "spi_clock_hz": clock_hz or 0.0,
        "ceiling_sps": spi_ceiling_sps(clock_hz or 0.0),
    }


def summarize_viam(rows: list, channels: list) -> dict:
    ok = [r for r in rows if r.get("latency_s") is not None]
    times = [r["t_s"] for r in ok]
    dur = span(times)
    lats = [r["latency_s"] for r in ok]
    return {
        "duration_s": dur,
        "n_calls": len(ok),
        "n_errors": len(rows) - len(ok),
        "call_rate_hz": (len(ok) / dur) if dur else 0.0,
        "channels": channels,
        "mean_latency_ms": (1000 * sum(lats) / len(lats)) if lats else 0.0,
        "min_latency_ms": (1000 * min(lats)) if lats else 0.0,
        "max_latency_ms": (1000 * max(lats)) if lats else 0.0,
    }


def bin_rate(times: list[float], bin_s: float, t_end: float) -> tuple[list, list]:
    """Count events per bin -> (bin_centers, rate_hz)."""
    if not times:
        return [], []
    last = max(times)
    end = max(t_end, last)
    n_bins = max(1, int(end / bin_s) + (1 if end % bin_s else 0))
    counts = [0] * n_bins
    for t in times:
        b = min(int(t / bin_s), n_bins - 1)
        counts[b] += 1
    centers, rates = [], []
    for i in range(n_bins):
        bin_start = i * bin_s
        width = min(bin_s, end - bin_start)
        if width <= 0:
            continue
        centers.append(bin_start + width / 2.0)
        rates.append(counts[i] / width)   # normalize partial trailing bin by true width
    return centers, rates


# ─────────────────────────────────────────────────────────────────────────────
# CSV / plot writers
# ─────────────────────────────────────────────────────────────────────────────
def write_direct_csv(path: Path, samples: list):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "channel", "raw", "voltage", "new_conversion", "note"])
        for s in samples:
            row = list(s)
            if len(row) == 5:        # normal sample, no note
                row.append("")
            w.writerow(row)


def write_viam_csv(path: Path, rows: list, channels: list):
    cols = ["t_s", "call_index", "latency_s"]
    for ch in channels:
        cols += [f"channel_{ch}_raw", f"channel_{ch}_voltage"]
    cols += ["error"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def make_plot(path: Path, direct: list, viam_rows: list, viam_channels: list,
              dsum: dict, vsum: dict, duration: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 13))
    fig.suptitle("MCP3008 pipeline rate check", fontsize=15, fontweight="bold")

    # Panel 1 — direct SPI conversion voltage stream on the bus
    ax = axes[0]
    valid = [s for s in direct if s[2] is not None]
    if valid:
        chans = sorted({s[1] for s in valid})
        for ch in chans:
            ts = [s[0] for s in valid if s[1] == ch]
            vs = [s[3] for s in valid if s[1] == ch]
            ax.plot(ts, vs, ".", markersize=3, label=f"CH{ch}")
        ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.set_title(f"1) Direct SPI — MCP3008 conversions   "
                 f"(SPI clock {dsum.get('spi_clock_hz', 0)/1e6:.2f} MHz, "
                 f"{dsum.get('conversion_rate_hz', 0):.1f} conv/s on bus)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("voltage (V)")
    ax.grid(True, alpha=0.3)

    # Panel 2 — viam server returned voltages
    ax = axes[1]
    if viam_rows and viam_channels:
        for ch in viam_channels:
            key = f"channel_{ch}_voltage"
            ts = [r["t_s"] for r in viam_rows if r.get(key) is not None]
            vs = [r[key] for r in viam_rows if r.get(key) is not None]
            if ts:
                ax.plot(ts, vs, "-o", markersize=2, linewidth=0.7, label=f"channel_{ch}")
        ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.set_title(f"2) Viam server — get_readings() values   "
                 f"({vsum.get('call_rate_hz', 0):.1f} calls/s, "
                 f"mean latency {vsum.get('mean_latency_ms', 0):.1f} ms)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("voltage (V)")
    ax.grid(True, alpha=0.3)

    # Panel 3 — binned rates over time (the actual throughput at each stage)
    ax = axes[2]
    t_end = duration
    conv_times = [s[0] for s in direct if s[2] is not None and s[4] == 1]
    c1, r1 = bin_rate(conv_times, 1.0, t_end)
    if c1:
        ax.plot(c1, r1, "-s", label=f"SPI conversions/s (mean {dsum.get('conversion_rate_hz',0):.1f})")
    call_times = [r["t_s"] for r in viam_rows if r.get("latency_s") is not None]
    c2, r2 = bin_rate(call_times, 1.0, t_end)
    if c2:
        ax.plot(c2, r2, "-^", label=f"viam get_readings/s (mean {vsum.get('call_rate_hz',0):.1f})")
    # SPI-clock conversion ceiling
    if dsum.get("ceiling_sps"):
        ax.axhline(dsum["ceiling_sps"], color="gray", linestyle="--", alpha=0.6,
                   label=f"SPI-clock ceiling {dsum['ceiling_sps']:.0f} conv/s")
    ax.set_title("3) Measured rate over time (1-second bins)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("rate (Hz)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def format_summary(dsum: dict, vsum: dict, d_err, v_err) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("MCP3008 PIPELINE RATE SUMMARY")
    lines.append("=" * 70)
    lines.append("")
    lines.append("[1] ADC SAMPLING RATE (ceiling set by SPI clock — no rate register)")
    if d_err:
        lines.append(f"    ERROR: {d_err}")
    else:
        lines.append(f"    SPI clock (driver)   : {dsum['spi_clock_hz']/1e6:.3f} MHz "
                     f"({dsum['spi_clock_hz']:.0f} Hz)")
        lines.append(f"    conversion ceiling   : {dsum['ceiling_sps']:.0f} conv/s "
                     f"(clock / {CLOCKS_PER_FRAME} clocks-per-frame)")
        lines.append("    (the MCP3008 has no internal conversion-rate register: every SPI")
        lines.append("     frame triggers one conversion, so the realized rate is bounded by")
        lines.append("     how fast frames are clocked — see [2] and [3] below)")
    lines.append("")
    lines.append("[2] RATE OF DATA ON SPI BUS (conversions this script clocks out)")
    if not d_err:
        lines.append(f"    measurement window   : {dsum['duration_s']:.2f} s")
        lines.append(f"    our SPI read rate    : {dsum['spi_read_rate_hz']:.1f} reads/s")
        lines.append(f"    conversions on bus   : {dsum['conversion_rate_hz']:.1f} conv/s (total)")
        for ch, r in dsum["per_channel_rate_hz"].items():
            lines.append(f"        CH{ch}             : {r:.1f} conv/s")
    lines.append("")
    lines.append("[3] RATE READ BY VIAM SERVER (get_readings on mcp3008)")
    if v_err:
        lines.append(f"    NOTE/ERROR: {v_err}")
    if vsum["n_calls"]:
        lines.append(f"    measurement window   : {vsum['duration_s']:.2f} s")
        lines.append(f"    get_readings rate    : {vsum['call_rate_hz']:.1f} calls/s")
        lines.append(f"    channels returned    : {vsum['channels']}")
        lines.append(f"    per-channel samples  : {vsum['call_rate_hz']:.1f} /s (1 per channel per call)")
        lines.append(f"    implied conversions  : {vsum['call_rate_hz'] * max(1, len(vsum['channels'])):.1f} conv/s")
        lines.append(f"    latency ms (min/mean/max): "
                     f"{vsum['min_latency_ms']:.1f} / {vsum['mean_latency_ms']:.1f} / {vsum['max_latency_ms']:.1f}")
        lines.append(f"    errors               : {vsum['n_errors']}")
    lines.append("")
    lines.append("=" * 70)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
async def amain(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    deadline = t0 + args.duration

    sampler = None
    sampler_thread = None
    if not args.no_spi:
        sampler = DirectSampler(bus=args.spi_bus, device=args.spi_device,
                                channels=args.channels, vref=args.vref,
                                max_speed_hz=args.spi_max_speed_hz,
                                t0=t0, deadline=deadline, poll_hz=args.poll_hz)

    if args.sequential:
        # Phase A: viam only (no SPI perturbation), then Phase B: standalone SPI.
        viam_rows, viam_channels, v_err = ([], [], "skipped (--no-viam)")
        if not args.no_viam:
            print(f"[seq] Phase A: polling viam server for {args.duration:.0f}s ...")
            viam_rows, viam_channels, v_err = await poll_viam(t0, deadline)
        if sampler is not None:
            print(f"[seq] Phase B: directly sampling SPI for {args.duration:.0f}s ...")
            t0b = time.perf_counter()
            sampler.t0 = t0b
            sampler.deadline = t0b + args.duration
            sampler.run()
    else:
        # Concurrent: SPI thread + viam async loop over the same window.
        if sampler is not None:
            sampler_thread = threading.Thread(target=sampler.run, daemon=True)
            sampler_thread.start()
            print(f"[concurrent] direct SPI sampler started ({args.duration:.0f}s)")
        viam_rows, viam_channels, v_err = ([], [], "skipped (--no-viam)")
        if not args.no_viam:
            print(f"[concurrent] polling viam server ({args.duration:.0f}s) ...")
            viam_rows, viam_channels, v_err = await poll_viam(t0, deadline)
        else:
            while time.perf_counter() < deadline:
                await asyncio.sleep(0.2)
        if sampler_thread is not None:
            sampler_thread.join(timeout=5)

    d_err = sampler.error if sampler else "skipped (--no-spi)"
    samples = sampler.samples if sampler else []
    clock_hz = sampler.clock_hz if sampler else None

    dsum = summarize_direct(samples, clock_hz) if samples else {
        "duration_s": 0, "n_reads": 0, "spi_read_rate_hz": 0, "n_conversions": 0,
        "conversion_rate_hz": 0, "per_channel_rate_hz": {}, "channels": [],
        "spi_clock_hz": clock_hz or 0.0, "ceiling_sps": spi_ceiling_sps(clock_hz or 0.0)}
    vsum = summarize_viam(viam_rows, viam_channels)

    # Write outputs
    write_direct_csv(out_dir / "adc_direct.csv", samples)
    write_viam_csv(out_dir / "viam_readings.csv", viam_rows, viam_channels)

    def _clean(err):
        return None if (not err or str(err).startswith("skipped")) else err
    summary = format_summary(dsum, vsum, _clean(d_err), _clean(v_err))
    (out_dir / "rates_summary.txt").write_text(summary + "\n")
    try:
        make_plot(out_dir / "adc_rates.png", samples, viam_rows, viam_channels,
                  dsum, vsum, args.duration)
        plot_note = f"  plot   : {out_dir/'adc_rates.png'}"
    except Exception as e:  # noqa: BLE001
        plot_note = f"  plot   : FAILED ({type(e).__name__}: {e})"

    print("\n" + summary)
    print("\nFiles written:")
    print(f"  csv    : {out_dir/'adc_direct.csv'}")
    print(f"  csv    : {out_dir/'viam_readings.csv'}")
    print(f"  summary: {out_dir/'rates_summary.txt'}")
    print(plot_note)


def main():
    p = argparse.ArgumentParser(description="Measure MCP3008 sampling / SPI / viam-server rates.")
    p.add_argument("--duration", type=float, default=15.0, help="measurement seconds (default 15)")
    p.add_argument("--spi-bus", type=int, default=0, help="SPI bus number (default 0)")
    p.add_argument("--spi-device", type=int, default=0, help="SPI device / CE number (default 0)")
    p.add_argument("--spi-max-speed-hz", type=int, default=1_000_000,
                   help="SPI clock for our direct sampler, Hz (default 1000000 — matches module)")
    p.add_argument("--channels", type=lambda s: [int(x) for x in s.split(",") if x != ""],
                   default=[4, 5, 6, 7], help="channels for the direct sampler to cycle, e.g. 0,1,2 (default 4,5,6,7)")
    p.add_argument("--vref", type=float, default=DEFAULT_VREF,
                   help=f"ADC reference voltage in volts (default {DEFAULT_VREF})")
    p.add_argument("--poll-hz", type=float, default=0.0,
                   help="direct SPI poll rate cap; 0 = as fast as possible (default)")
    p.add_argument("--out-dir", default=None, help="output dir (default ./out_<timestamp>)")
    p.add_argument("--sequential", action="store_true",
                   help="measure viam then SPI separately (avoids observer effect)")
    p.add_argument("--no-spi", action="store_true", help="skip direct SPI measurement")
    p.add_argument("--no-viam", action="store_true", help="skip viam server measurement")
    args = p.parse_args()
    if not args.channels:
        args.channels = [0]
    if args.out_dir is None:
        args.out_dir = "out_" + time.strftime("%Y%m%d_%H%M%S")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
