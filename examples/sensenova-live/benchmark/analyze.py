# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Replay the raw SenseNova packing traces into tables, CSVs, and figures."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from math import ceil, inf, isfinite
from pathlib import Path
import random


LIMITS_MS = (500, 1_000, 2_500)
PERCENTILES = (0.50, 0.95, 0.99)
SLOW_MS = 400
BOOTSTRAPS = 1_000
COUNT_KEYS = (
    "frames", "frames_without_matched_decision", "matched", "correct_ontime",
    "incorrect_ontime", "late", "incorrect_late", "unmatched", "unmatched_measured",
    "duplicate", "warmup_matched", "scene_ontime", "scene_late_correct",
    "scene_incorrect_only", "scene_missing", "scene_no_frame", "skipped_slots",
)
GPU_LABEL = {"NVIDIA_B200": "B200", "NVIDIA_RTX6000_PRO": "RTX PRO 6000"}
COLORS = {"NVIDIA_B200": "#17766d", "NVIDIA_RTX6000_PRO": "#a94d2a"}


@dataclass
class Run:
    gpu: str
    start: str
    seed: int
    mode: str
    duration: float
    counts: Counter
    # One record per unique decision matched to a measured source frame.
    decisions: list[dict]
    # One record per planned scene, including windows with no frame or answer.
    scenes: list[dict]
    source: str
    error: str | None

    @property
    def name(self):
        return f"{self.start} / seed {self.seed}"


def resolve_run(capture, session, start, source):
    windows = {s["id"]: s for s in session["scenes"]}
    measured = sorted((s for s in windows.values() if not s["warmup"]), key=lambda s: s["id"])
    if not measured:
        raise ValueError(f"{source}: session has no measured windows")
    origin = measured[0]["start_s"]
    frames = {}
    first_sent = {}
    counts = Counter({key: 0 for key in COUNT_KEYS})
    counts["skipped_slots"] = sum(
        not windows[slot["scene"]]["warmup"] for slot in session.get("skipped_slots", [])
    )
    for frame in session["frames"]:
        stamp = frame["capture_time_us"]
        if stamp in frames:
            raise ValueError(f"{source}: duplicate submitted capture timestamp {stamp}")
        frames[stamp] = frame
        if windows[frame["scene"]]["warmup"]:
            continue
        counts["frames"] += 1
        scene_id = frame["scene"]
        first_sent[scene_id] = min(frame["sent_s"], first_sent.get(scene_id, inf))

    seen = set()
    decisions = []
    by_scene = defaultdict(list)
    for decision in sorted(session["decisions"], key=lambda d: d["received_s"]):
        stamp = decision["capture_time_us"]
        received = decision["received_s"]
        frame = frames.get(stamp)
        if frame is None:
            counts["unmatched"] += 1
            counts["unmatched_measured"] += received >= origin
            continue
        if stamp in seen:
            counts["duplicate"] += 1
            continue
        seen.add(stamp)
        window = windows[frame["scene"]]
        if window["warmup"]:
            counts["warmup_matched"] += 1
            continue

        if received < frame["sent_s"]:
            raise ValueError(f"{source}: decision timestamp precedes its source frame")
        if not isfinite(decision["step_ms"]) or decision["step_ms"] < 0:
            raise ValueError(f"{source}: invalid server-side step time")
        correct = decision["choice"] == window["expected"]
        ontime = received <= window["end_s"]
        counts["matched"] += 1
        counts["late"] += not ontime
        counts["incorrect_late"] += not correct and not ontime
        counts["incorrect_ontime"] += not correct and ontime
        counts["correct_ontime"] += correct and ontime
        row = {
            "received_s": received - origin,
            "step_ms": decision["step_ms"],
            "frame_ms": (received - frame["sent_s"]) * 1000,
            "scene": frame["scene"],
            "correct": correct,
            "ontime": ontime,
        }
        decisions.append(row)
        by_scene[frame["scene"]].append(row)
    counts["frames_without_matched_decision"] = counts["frames"] - counts["matched"]

    scenes = []
    for window in measured:
        scene_id = window["id"]
        sent = first_sent.get(scene_id)
        answers = by_scene[scene_id]
        first_correct = next((answer for answer in answers if answer["correct"]), None)
        if sent is None:
            outcome = "scene_no_frame"
        elif not answers:
            outcome = "scene_missing"
        elif not first_correct:
            outcome = "scene_incorrect_only"
        elif not first_correct["ontime"]:
            outcome = "scene_late_correct"
        else:
            outcome = "scene_ontime"
        counts[outcome] += 1
        latency = (first_correct["received_s"] + origin - sent) * 1000 if first_correct else None
        scenes.append({
            "scene": scene_id, "fixture": window["fixture"], "expected": window["expected"],
            "start_s": window["start_s"] - origin, "outcome": outcome,
            "latency_ms": latency,
        })

    return Run(
        gpu=capture["gpu"], start=str(start),
        seed=session["seed"], mode=session["mode"],
        duration=sum(window["end_s"] - window["start_s"] for window in measured),
        counts=counts, decisions=decisions, scenes=scenes, source=source, error=session.get("error"),
    )


def load_runs(root):
    files = sorted(set(root.rglob("capture.json")) | set(root.rglob("fixed.json")))
    if not files:
        raise ValueError(f"No capture.json or fixed.json found in {root}")
    runs = []
    setup_errors = []
    study_pin = None
    for path in files:
        capture = json.loads(path.read_text())
        relative = str(path.relative_to(root))
        if capture["schema"] != 1:
            raise ValueError(f"{relative}: unknown trace schema")
        pin = (
            capture["image"], capture["weights"], capture.get("fps"), capture.get("protocol_sha256"),
            {name: info["sha256"] for name, info in capture["fixtures"].items()},
        )
        if study_pin is not None and pin != study_pin:
            raise ValueError(f"{relative}: fixture hashes, deployment digests, frame rate or protocol differ")
        study_pin = pin
        start = capture.get("start_id") or capture.get("revision") or str(path.relative_to(root).parent)
        for session in capture["sessions"]:
            if session.get("error") and not all("start_s" in scene for scene in session["scenes"]):
                setup_errors.append({"source": relative, "seed": session["seed"], "error": session["error"]})
            else:
                runs.append(resolve_run(capture, session, start, relative))
    plans = {}
    for run in runs:
        if run.mode != "main":
            continue
        sequence = [(s["fixture"], s["expected"]) for s in run.scenes]
        if run.seed in plans and plans[run.seed] != sequence:
            raise ValueError(f"{run.source}: seed {run.seed} has a different fixture order")
        plans[run.seed] = sequence
    return runs, files, setup_errors


def sample_values(run, metric):
    if metric == "scene_ms":
        return [
            s["latency_ms"]
            for s in run.scenes
            if s["outcome"] == "scene_ontime"
        ]
    return [decision[metric] for decision in run.decisions]


def quantile(values, probability):
    """Nearest rank gives the threshold reached by the empirical CDF."""
    return values[max(ceil(len(values) * probability) - 1, 0)] if values else None


def summarize(runs):
    stats = {}
    for metric in ("step_ms", "frame_ms", "scene_ms"):
        values = sorted(value for run in runs for value in sample_values(run, metric))
        stats[metric] = {"n": len(values)}
        for probability in PERCENTILES:
            stats[metric][f"p{round(probability * 100)}"] = quantile(values, probability)

    counts = Counter()
    for run in runs:
        counts.update(run.counts)

    scenes = [scene for run in runs for scene in run.scenes]
    duration = sum(run.duration for run in runs)
    return {
        "stats": stats, "counts": dict(counts), "scenes": len(scenes), "duration_s": duration,
        "usable_per_second": counts["correct_ontime"] / duration if duration else None,
        "thresholds": {
            str(limit): sum(
                scene["outcome"] == "scene_ontime" and (
                    scene["latency_ms"] <= limit + 0.000001 or limit == LIMITS_MS[-1]
                ) for scene in scenes
            ) / len(scenes) if scenes else None
            for limit in LIMITS_MS
        },
        "slow_steps": sum(d["step_ms"] > SLOW_MS for run in runs for d in run.decisions),
    }


def tail_support(runs, metric, stats):
    sources = [
        (value, run.start, run.name) for run in runs for value in sample_values(run, metric)
    ]
    n = len(sources)
    cutoff = stats["p99"]
    # Include all ties at the cutoff because quantile location is not unique.
    tail = [source for source in sources if cutoff is not None and source[0] >= cutoff]
    tail_starts = len({item[1] for item in tail})
    tail_sessions = len({item[2] for item in tail})
    enough = n >= 1000 and len(runs) >= 4 and tail_starts >= 2 and tail_sessions >= 2
    return {
        "n": n, "sessions": len(runs), "starts": len({run.start for run in runs}),
        "tail_n": len(tail), "tail_starts": tail_starts, "tail_sessions": tail_sessions,
        "passes_sample_rule": bool(enough and cutoff is not None and isfinite(cutoff)),
    }


def flatten(summary):
    data = {"usable_per_second": summary["usable_per_second"]}
    data.update({f"within_{key}_ms": value for key, value in summary["thresholds"].items()})
    for metric, values in summary["stats"].items():
        for key, value in values.items():
            if key.startswith("p"):
                data[f"{metric}_{key}"] = value
    return data


def uncertainty(runs):
    """Resample whole sessions within each observed instance start."""
    strata = defaultdict(list)
    for run in runs:
        strata[run.start].append(run)
    rng = random.Random(17_731)
    boot = defaultdict(list)
    if len(runs) >= 4 and all(len(group) >= 2 for group in strata.values()):
        for _ in range(BOOTSTRAPS):
            draw = [choice for group in strata.values() for choice in rng.choices(group, k=len(group))]
            for key, value in flatten(summarize(draw)).items():
                if value is not None:
                    boot[key].append(value)

    # With two instance starts, each of these is the estimate for one start.
    omit_one = defaultdict(list)
    if len(strata) >= 2:
        for excluded in strata:
            draw = [run for run in runs if run.start != excluded]
            for key, value in flatten(summarize(draw)).items():
                if value is not None:
                    omit_one[key].append(value)

    return {
        "session_bootstrap_95": {
            key: [quantile(sorted(values), 0.025), quantile(sorted(values), 0.975)]
            for key, values in boot.items()
        },
        "leave_one_start_out_range": {
            key: [min(values), max(values)] for key, values in omit_one.items()
        },
    }


def rtx_slow_gate(runs):
    rtx = [
        run for run in runs
        if run.gpu == "NVIDIA_RTX6000_PRO" and run.mode == "main" and not run.error
    ]
    per_start = Counter()
    affected_sessions = 0
    starts = {run.start for run in rtx}
    for run in rtx:
        n = sum(decision["step_ms"] > SLOW_MS for decision in run.decisions)
        per_start[run.start] += n
        affected_sessions += n > 0
    return {
        "threshold_ms": SLOW_MS, "per_start": dict(per_start), "affected_sessions": affected_sessions,
        "repeats": len(starts) >= 2 and all(per_start[s] >= 2 for s in starts) and affected_sessions >= 2,
    }


def serializable(value):
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if value == inf:
        return "unreached"
    return value


def format_value(value, digits=1):
    if value == inf:
        return "Unreached"
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def format_percentage(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def format_range(interval, formatter=format_value):
    return "—" if not interval else "–".join(formatter(value) for value in interval)


def format_quantiles(stats):
    return " / ".join(format_value(stats[name]) for name in ("p50", "p95", "p99"))


def markdown(out, groups, run_rows, starts, diagnostic):
    lines = [
        "# Generated benchmark tables", "",
        "All latencies are in milliseconds. Scene quantiles are conditional on a correct answer "
        "arriving before the scene ends. The completion rates use all planned transitions. "
        "The deadline column uses the actual scene boundary, including any time lost before the first frame was sent.", "",
        "| GPU | Sessions / starts | Scenes | Correct by 500 ms | Correct by 1 s | Correct by deadline | Usable decisions/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gpu, group in groups.items():
        row = group["summary"]
        threshold = row["thresholds"]
        lines.append(
            f"| {GPU_LABEL[gpu]} | {group['sessions']} / {group['starts']} | "
            f"{row['scenes']} | {' | '.join(format_percentage(threshold[str(t)]) for t in LIMITS_MS)} | "
            f"{row['usable_per_second']:.2f} |"
        )

    lines += [
        "", "| GPU | Timing | N | p50 | p95 | p99 | p99 sample rule | Top-tail sessions / starts |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    metric_labels = {"step_ms": "Server step", "frame_ms": "Frame to decision", "scene_ms": "Scene catch-up"}
    for gpu, group in groups.items():
        for metric, values in group["summary"]["stats"].items():
            tail = group["p99_support"][metric]
            coverage = "Met" if tail["passes_sample_rule"] else "Limited"
            lines.append(
                f"| {GPU_LABEL[gpu]} | {metric_labels[metric]} | {values['n']} | "
                f"{' | '.join(format_value(values[name]) for name in ('p50', 'p95', 'p99'))} | "
                f"{coverage} | {tail['tail_sessions']} / {tail['tail_starts']} |"
            )

    lines += [
        "", "The p99 sample rule requires at least 1,000 observations, four sessions, "
        "and observations at or above the percentile from at least two sessions on "
        "two instance starts. A value marked Limited is descriptive, even if finite.", "",
        "| GPU | Start | Runs | Correct by deadline | Usable/s | Server p50 / p95 / p99 | Server steps >400 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for start in starts:
        summary = start["summary"]
        lines.append(
            f"| {GPU_LABEL[start['gpu']]} | {start['start']} | {start['sessions']} | "
            f"{format_percentage(summary['thresholds']['2500'])} | {summary['usable_per_second']:.2f} | "
            f"{format_quantiles(summary['stats']['step_ms'])} | {summary['slow_steps']} |"
        )

    lines += [
        "",
        "| GPU | Metric | Estimate | Within-start session bootstrap 95% interval | Leave-one-start-out range |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for gpu, group in groups.items():
        for key, estimate in flatten(group["summary"]).items():
            formatter = format_percentage if key.startswith("within_") else format_value
            lines.append(
                f"| {GPU_LABEL[gpu]} | {key.replace('_', ' ')} | {formatter(estimate)} | "
                f"{format_range(group['session_bootstrap_95'].get(key), formatter)} | "
                f"{format_range(group['leave_one_start_out_range'].get(key), formatter)} |"
            )

    lines += [
        "", "| GPU | Matched decisions | Correct on time | Incorrect on time | Late | Incorrect and late | Unmatched all / measured | Duplicates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gpu, group in groups.items():
        c = group["summary"]["counts"]
        lines.append(
            f"| {GPU_LABEL[gpu]} | {c['matched']} | {c['correct_ontime']} | {c['incorrect_ontime']} | "
            f"{c['late']} | {c['incorrect_late']} | {c['unmatched']} / {c['unmatched_measured']} | {c['duplicate']} |"
        )

    lines += [
        "", "| GPU | Scenes correct on time | Correct only after deadline | Incorrect only | Missing | No frame sent |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gpu, group in groups.items():
        c = group["summary"]["counts"]
        lines.append(
            f"| {GPU_LABEL[gpu]} | {c['scene_ontime']} | {c['scene_late_correct']} | "
            f"{c['scene_incorrect_only']} | {c['scene_missing']} | {c['scene_no_frame']} |"
        )

    lines += [
        "", "A late decision is matched to a scene that ended before it reached the client. "
        "Incorrect and late overlaps Late. A missing scene has submitted frames and no matched "
        "decision by the end of trace collection. Frame sampling means many submitted frames "
        "never receive a decision by design. The reported decision counts exclude known warm-up "
        "frames, except that Unmatched all and Duplicates cover the entire session.", "",
        "## Per-session results", "",
        "| GPU | Start / seed | Main scenes | Within 500 ms / 1 s / deadline | Matched N | Usable/s | Model p50 / p95 / p99 | Frame p50 / p95 / p99 | Scene p50 / p95 / p99 | Late / incorrect / unmatched | >400 ms steps |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run, summary in run_rows:
        c = summary["counts"]
        ontime = " / ".join(format_percentage(summary["thresholds"][str(t)]) for t in LIMITS_MS)
        quantiles = " | ".join(format_quantiles(s) for s in summary["stats"].values())
        lines.append(
            f"| {GPU_LABEL[run.gpu]} | {run.name} | {summary['scenes']} | {ontime} | "
            f"{c['matched']} | {summary['usable_per_second']:.2f} | {quantiles} | "
            f"{c['late']} / {c['incorrect_late'] + c['incorrect_ontime']} / {c['unmatched']} | {summary['slow_steps']} |"
        )
    lines += ["", "Per-run percentiles are descriptive. The CSV includes all per-run counts.", ""]

    if diagnostic:
        lines += [
            "## Fixed-scene control", "",
            "| RTX diagnostic session | Matched N | Model p50 / p95 / p99 | Model steps >400 ms |",
            "| --- | ---: | ---: | ---: |",
        ]
        for run, summary in diagnostic:
            lines.append(
                f"| {run.mode}, {run.name} | {summary['counts']['matched']} | "
                f"{format_quantiles(summary['stats']['step_ms'])} | {summary['slow_steps']} |"
            )

    (out / "tables.md").write_text("\n".join(lines) + "\n")


def write_csv(path, items):
    if items:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, items[0].keys())
            writer.writeheader()
            writer.writerows(items)


def plots(out, groups, main, fixed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "svg.hashsalt": "live-packing-check-study-v1", "svg.fonttype": "none",
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#192523", "text.color": "#192523",
    })
    plt.rcParams["savefig.facecolor"] = "white"

    def save(figure, name):
        figure.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for gpu, runs in groups.items():
        denominator = sum(len(run.scenes) for run in runs)
        curve = sorted(v for run in runs for v in sample_values(run, "scene_ms"))
        if denominator:
            ax.step(
                [0, *curve, LIMITS_MS[-1]],
                [0, *(100 * i / denominator for i in range(1, len(curve) + 1)),
                 100 * len(curve) / denominator], where="post",
                linewidth=2.2, label=f"{GPU_LABEL[gpu]} ({denominator} changes)", color=COLORS[gpu],
            )
    for t in LIMITS_MS[:-1]:
        ax.axvline(t, color="#aebbb8", linewidth=1, linestyle="--")
    ax.set(
        title="How quickly the checklist catches up", xlabel="Time from first scene frame (ms)",
        ylabel="Scene changes answered correctly (%)", xlim=(0, 2500), ylim=(0, 103),
    )
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "scene-catch-up")

    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for gpu, runs in groups.items():
        values = sorted(v for run in runs for v in sample_values(run, "step_ms"))
        if values:
            ax.step(values, [100 * i / len(values) for i in range(1, len(values) + 1)],
                    where="post", color=COLORS[gpu], linewidth=2,
                    label=f"{GPU_LABEL[gpu]} ({len(values)} steps)")
    ax.axvline(SLOW_MS, color="#aebbb8", linewidth=1, linestyle="--", label="400 ms slow-step threshold")
    ax.set(title="Distribution of server step times", xlabel="Server step (ms)",
           ylabel="Completed steps (%)", ylim=(0, 103))
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "model-step-distribution")

    for metric, label, chart in (
        ("step_ms", "Server step (ms)", "session-timeseries"),
        ("frame_ms", "Frame to decision (ms)", "frame-timeseries"),
        ("scene_ms", "First correct scene change (ms)", "scene-timeseries"),
    ):
        series_grid(plt, groups, metric, label, chart, save)

    if fixed:
        last_start = {(r.gpu, r.start) for r in fixed}
        fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
        for mode, runs, color in (
            ("Changing scenes", [r for r in main if (r.gpu, r.start) in last_start], "#a94d2a"),
            ("Fixed scene", fixed, "#17766d"),
        ):
            values = sorted(d["step_ms"] for r in runs for d in r.decisions)
            if values:
                ax.step(values, [100 * i / len(values) for i in range(1, len(values) + 1)],
                        where="post", linewidth=2, color=color, label=f"{mode} (n={len(values)})")
        ax.axvline(SLOW_MS, color="#aebbb8", linewidth=1, linestyle="--")
        ax.set(title="RTX PRO 6000 diagnostic on the same start", xlabel="Server step (ms)",
               ylabel="Completed steps (%)", ylim=(0, 103))
        ax.legend(loc="lower right", frameon=False)
        ax.grid(axis="y", alpha=0.25)
        save(fig, "diagnostic")


def series_grid(plt, groups, metric, label, chart, save):
    plot_rows = max(map(len, groups.values()))
    fig, axes = plt.subplots(
        plot_rows, len(groups), squeeze=False, sharex=True, sharey=True,
        figsize=(5.6 * len(groups), 1.65 * plot_rows + 1.1), layout="constrained",
    )
    for column, (gpu, runs) in enumerate(groups.items()):
        for index, ax in enumerate(axes[:, column]):
            if index >= len(runs):
                ax.set_visible(False)
                continue
            run = runs[index]
            if metric == "scene_ms":
                correct = [s for s in run.scenes if s["outcome"] == "scene_ontime"]
                missed = [s for s in run.scenes if s["outcome"] != "scene_ontime"]
                ax.scatter([s["start_s"] for s in correct], [s["latency_ms"] for s in correct],
                           color=COLORS[gpu], s=16)
                ax.scatter([s["start_s"] for s in missed], [2500 for s in missed],
                           color="#5b625e", marker="x", s=24)
                ax.axhline(500, color="#aebbb8", linewidth=0.7, linestyle="--")
            else:
                rows = run.decisions
                ax.plot([d["received_s"] for d in rows], [d[metric] for d in rows],
                        color=COLORS[gpu], linewidth=0.8, alpha=0.7)
                ax.scatter([d["received_s"] for d in rows], [d[metric] for d in rows],
                           color=COLORS[gpu], s=5)
                if metric == "step_ms":
                    ax.axhline(SLOW_MS, color="#aebbb8", linewidth=0.7, linestyle="--")
            ax.set_title(f"{GPU_LABEL[gpu]} · {run.name}", loc="left", fontsize=9)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.25)
    fig.supxlabel("Seconds into measurement")
    fig.supylabel(label)
    fig.suptitle(label + " by run" + (" · × marks a deadline miss" if metric == "scene_ms" else ""))
    save(fig, chart)


def analyze(raw, out, *, no_charts=False):
    runs, files, setup_errors = load_runs(raw)
    main = [run for run in runs if run.mode == "main"]
    fixed = [run for run in runs if run.mode == "fixed"]
    by_gpu = defaultdict(list)
    for run in main:
        by_gpu[run.gpu].append(run)
    if not by_gpu:
        raise ValueError(f"No completed main sessions in {raw}")
    grouped = {gpu: by_gpu[gpu] for gpu in GPU_LABEL if gpu in by_gpu}
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for gpu, observations in grouped.items():
        summary = summarize(observations)
        groups[gpu] = {
            "summary": summary,
            "sessions": len(observations), "starts": len({run.start for run in observations}),
            "p99_support": {
                metric: tail_support(observations, metric, stats)
                for metric, stats in summary["stats"].items()
            },
            **uncertainty(observations),
        }

    run_rows = [(run, summarize([run])) for run in main]
    starts = []
    for gpu, observations in grouped.items():
        for start in sorted({run.start for run in observations}):
            group = [run for run in observations if run.start == start]
            starts.append({"gpu": gpu, "start": start, "sessions": len(group), "summary": summarize(group)})
    start_ids = {(r.gpu, r.start) for r in fixed}
    diagnostic = [
        (run, summarize([run])) for run in runs if (run.gpu, run.start) in start_ids
    ]
    metadata = {"gpu": groups, "starts": starts, "rtx_slow_gate": rtx_slow_gate(main), "input_files": [
        str(path.relative_to(raw)) for path in files
    ], "setup_errors": setup_errors, "capture_errors": [
        {"source": run.source, "seed": run.seed, "error": run.error}
        for run in runs if run.error
    ], "diagnostic": [
        {"start": run.start, "mode": run.mode, "seed": run.seed, "summary": summary}
        for run, summary in diagnostic
    ]}
    (out / "metrics.json").write_text(json.dumps(serializable(metadata), indent=2, allow_nan=False) + "\n")
    markdown(out, groups, run_rows, starts, diagnostic)
    write_csv(out / "runs.csv", [
        {
            "gpu": run.gpu, "start": run.start, "seed": run.seed,
            "mode": run.mode, "source": run.source, "error": run.error, "seconds": run.duration,
            "scenes": result["scenes"], **result["counts"], "slow_steps": result["slow_steps"],
            **serializable(flatten(result)),
        } for run, result in run_rows + [(r, summarize([r])) for r in fixed]
    ])
    write_csv(out / "scenes.csv", [
        {"gpu": run.gpu, "start": run.start, "seed": run.seed, **scene}
        for run in main for scene in run.scenes
    ])
    if not no_charts:
        plots(out, grouped, main, fixed)
    return metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, help="Recursively read capture.json and fixed.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--no-charts", action="store_true")
    args = cli.parse_args()
    analyze(args.raw, args.out, no_charts=args.no_charts)


if __name__ == "__main__":
    main()
