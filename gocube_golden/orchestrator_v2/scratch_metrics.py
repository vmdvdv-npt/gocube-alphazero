"""Validation history and resumable training interval statistics."""
from __future__ import annotations

from ..process_supervision import atomic_write_text


HEADS = ("policy", "wdl", "ownership", "score")


def record_step(progress, metrics, seconds, peak_bytes):
    # This partial interval travels with progress through saves and pauses.
    acc = progress.setdefault("interval", {
        "steps": 0, "seconds": 0., "positions": 0, "norm": 0., "clipped": 0,
        "peak": None, "losses": dict.fromkeys(metrics["losses"], 0.),
    })
    acc["steps"] += 1
    acc["seconds"] += seconds
    acc["positions"] += metrics["batch_size"]
    norm = metrics["grad_norm_before_clip"]
    acc["norm"] += norm
    acc["clipped"] += int(norm > metrics["gradient_clip"])
    if peak_bytes is not None:
        acc["peak"] = max(acc["peak"] or 0, peak_bytes)
    for key in acc["losses"]:
        acc["losses"][key] += metrics["losses"][key]


def validation_row(progress, step, lr, stage, losses, peak_bytes):
    acc = progress.pop("interval")
    count = acc["steps"]
    training = {k: v / count for k, v in acc["losses"].items()}
    training["total"] = sum(training.values())
    return {
        "step": step, "lr": lr, "stage": stage, "training": training, **losses,
        "interval_steps": count, "grad_norm_before_clip": acc["norm"] / count,
        "gradient_clipping_rate": acc["clipped"] / count,
        "positions_per_second": acc["positions"] / acc["seconds"],
        "gpu_memory_peak_bytes": (max(acc["peak"] or 0, peak_bytes)
                                  if peak_bytes is not None else acc["peak"]),
    }


def write_curves(root, rows):
    """Independent y scales keep a small change in Policy visible."""
    last = rows[-1]["step"]
    heads = [*HEADS, *(k for k in ("area_nll", "mlv_nll") if k in rows[-1]["training"])]
    height = 560 + 255 * ((len(heads) - 3) // 2)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
           'font-family="sans-serif" font-size="14">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="30" y="26">Loss by update</text>',
           '<text x="210" y="26" fill="#1464ad">Train (interval mean)</text>',
           '<text x="400" y="26" fill="#be4821">Validation</text>']
    for i, head in enumerate(heads):
        series = [[r["training"][head] for r in rows], [r[head] for r in rows]]
        lo, hi = min(map(min, series)), max(map(max, series))
        pad = (hi - lo) * .05 or .001
        lo, hi = lo - pad, hi + pad
        svg.extend([f'<g transform="translate({90 + i % 2 * 470}, {82 + i // 2 * 255})">',
                    f'<text y="-16" font-weight="bold">{head.upper()}</text>',
                    '<path d="M0 0V170H350" fill="none" stroke="#8995a3"/>',
                    f'<text x="-8" y="6" text-anchor="end">{hi:.5g}</text>',
                    f'<text x="-8" y="172" text-anchor="end">{lo:.5g}</text>',
                    '<text y="192">0</text>',
                    f'<text x="350" y="192" text-anchor="end">{last}</text>'])
        for color, values in zip(("#1464ad", "#be4821"), series):
            points = []
            for row, value in zip(rows, values):
                x = 350 * row["step"] / last
                y = 170 * (hi - value) / (hi - lo)
                points.append(f"{x:.2f},{y:.2f}")
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"/>')
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
        svg.append('</g>')
    atomic_write_text(root / "metrics/heads.svg", "\n".join([*svg, "</svg>"]), strict=True)
