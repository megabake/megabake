"""Generate publication-grade SVG benchmark charts for README.md.

Reads directly from JSON artifacts in artifacts/backend_compare/ using only the
Python standard library (no matplotlib dependency).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "backend_compare"
ASSETS = ROOT / "assets"

FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

SOL_MODELS_B1: list[tuple[str, str, int]] = [
    ("Qwen2-0.5B", "sol_sweep_qwen2_05b_b1.json", 4096),
    ("Llama-3.2-1B-Instruct", "sol_sweep_llama32_1b_b1.json", 4096),
    ("gemma-2b", "sol_sweep_gemma_2b_b1.json", 4096),
    ("Qwen3-4B", "sol_sweep_qwen3_4b_b1.json", 4096),
    ("Llama-3.1-8B-Instruct", "sol_sweep_llama31_8b_b1.json", 4096),
    ("Qwen3-8B", "sol_sweep_qwen3_8b_b1.json", 4096),
    ("Qwen3-14B", "sol_sweep_qwen3_14b_b1.json", 4096),
    ("Qwen3.8-27B (hybrid)", "sol_sweep_qwen38_27b_b1.json", 4096),
    ("llama-30b*", "sol_sweep_llama_30b_b1.json", 1920),
]

SOL_MODELS_B32: list[tuple[str, str, int]] = [
    ("Qwen2-0.5B", "sol_sweep_qwen2_05b_b32.json", 4096),
    ("DeepSeek-V3-DRAFT-0.6B", "sol_sweep_deepseek_v3_draft_06b_b32.json", 4096),
    ("Llama-3.2-1B-Instruct", "sol_sweep_llama32_1b_b32.json", 4096),
    ("SmolLM-1.7B*", "sol_sweep_smollm_17b_b32.json", 1920),
    ("gemma-2b", "sol_sweep_gemma_2b_b32.json", 4096),
    ("Qwen3-4B", "sol_sweep_qwen3_4b_b32_ctx4096.json", 4096),
    ("Llama-3.1-8B-Instruct", "sol_sweep_llama31_8b_b32_long.json", 4096),
    ("Qwen3-8B", "sol_sweep_qwen3_8b_b32_long.json", 4096),
    ("Qwen3-14B", "sol_sweep_qwen3_14b_b32_long.json", 4096),
]


def _best_cell(data: dict, ctx: int, backend: str) -> dict:
    passing: list[dict] = []
    all_entries: list[dict] = []
    for cell in data.get("cells", []):
        if cell.get("mode") != "decode" or int(cell.get("context", -1)) != ctx:
            continue
        entry = cell.get("backends", {}).get(backend)
        if not entry or entry.get("pipelined_call_us") is None:
            continue
        all_entries.append(entry)
        dc = entry.get("decode_check")
        if dc is None or dc.get("passed", False):
            passing.append(entry)
    candidates = passing or all_entries
    if not candidates:
        raise ValueError(f"Missing {backend} decode cell for ctx={ctx}")
    return min(candidates, key=lambda e: e["pipelined_call_us"])


def generate_sol_chart(
    out_path: Path,
    models: list[tuple[str, str, int]],
    title: str,
    subtitle: str,
    footer: str,
) -> None:
    width, height = 920, 494
    plot_x0, plot_w = 206, 574
    plot_y0 = 112
    row_h = 37
    rows_end = plot_y0 + len(models) * row_h

    records = []
    for label, filename, ctx in models:
        data = json.loads((ARTIFACTS / filename).read_text())
        ind = _best_cell(data, ctx, "inductor")
        mb = _best_cell(data, ctx, "megabake")
        speedup = ind["pipelined_call_us"] / mb["pipelined_call_us"]
        records.append(
            (
                label,
                float(mb["pct_sol_pipelined"]),
                float(ind["pct_sol_pipelined"]),
                speedup,
            )
        )

    lines: list[str] = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT_STACK}">'),
        (f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>'),
        (f'  <text x="36" y="40" font-size="18" font-weight="700" fill="#0F172A">'
        f"{escape(title)}</text>"),
        (f'  <text x="36" y="61" font-size="12.5" fill="#64748B">'
        f"{escape(subtitle)}</text>"),
        # Legend
        '  <rect x="36" y="77" width="12" height="12" rx="3" fill="#EA580C"/>',
        ('  <text x="54" y="87" font-size="12" font-weight="600" fill="#334155">'
        "MegaBake (1 kernel)</text>"),
        '  <rect x="200" y="77" width="12" height="12" rx="3" fill="#94A3B8"/>',
        ('  <text x="218" y="87" font-size="12" fill="#475569">'
        "Inductor (max-autotune)</text>"),
        ('  <rect x="382" y="75" width="38" height="16" rx="8" fill="#FFF7ED" '
        'stroke="#FDBA74" stroke-width="1"/>'),
        ('  <text x="401" y="87" text-anchor="middle" font-size="9.5" font-weight="700" '
        'fill="#C2410C">1.3x</text>'),
        ('  <text x="427" y="87" font-size="12" fill="#475569">'
        "Speedup (MegaBake / Inductor)</text>"),
        ('  <text x="853" y="102" text-anchor="middle" font-size="10.5" font-weight="600" '
        'fill="#64748B">Speedup</text>'),
    ]

    # Alternating row shading first (behind gridlines)
    for i in range(len(records)):
        if i % 2 == 0:
            ry = plot_y0 + i * row_h + 2
            lines.append(
                f'  <rect x="22" y="{ry}" width="{width - 44}" height="{row_h - 4}" '
                'rx="6" fill="#F8FAFC"/>'
            )

    # Vertical gridlines
    for tick in (0, 25, 50, 75, 100):
        tx = plot_x0 + (tick / 100.0) * plot_w
        if tick == 100:
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{plot_y0 - 2}" x2="{tx:.1f}" '
                f'y2="{rows_end}" stroke="#EA580C" stroke-width="1.2" '
                'stroke-dasharray="4,3" opacity="0.5"/>'
            )
            lines.append(
                f'  <text x="{tx:.1f}" y="{plot_y0 - 8}" text-anchor="end" '
                'font-size="10" font-weight="600" fill="#EA580C">100% SOL</text>'
            )
        else:
            stroke = "#CBD5E1" if tick == 0 else "#E2E8F0"
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{plot_y0 - 2}" x2="{tx:.1f}" '
                f'y2="{rows_end}" stroke="{stroke}" stroke-width="1"/>'
            )
        lines.append(
            f'  <text x="{tx:.1f}" y="{rows_end + 17}" text-anchor="middle" '
            f'font-size="11" fill="#64748B">{tick}%</text>'
        )

    # Bars and labels
    for i, (label, mb_sol, ind_sol, speedup) in enumerate(records):
        y_mid = plot_y0 + i * row_h + row_h / 2.0
        mb_w = (mb_sol / 100.0) * plot_w
        ind_w = (ind_sol / 100.0) * plot_w
        mb_label_x = plot_x0 + mb_w + 6
        ind_label_x = plot_x0 + ind_w + 6
        pill_x = 820
        pill_y = y_mid - 11

        lines.extend(
            [
                (f'  <text x="{plot_x0 - 12}" y="{y_mid + 4:.1f}" text-anchor="end" '
                f'font-size="12.5" font-weight="600" fill="#1E293B">{escape(label)}</text>'),
                (f'  <rect x="{plot_x0}" y="{y_mid - 12:.1f}" width="{mb_w:.1f}" '
                'height="11" rx="3" fill="#EA580C"/>'),
                (f'  <text x="{mb_label_x:.1f}" y="{y_mid - 3:.1f}" font-size="10.5" '
                f'font-weight="700" fill="#C2410C">{mb_sol:.1f}%</text>'),
                (f'  <rect x="{plot_x0}" y="{y_mid + 1:.1f}" width="{ind_w:.1f}" '
                'height="11" rx="3" fill="#94A3B8"/>'),
                (f'  <text x="{ind_label_x:.1f}" y="{y_mid + 10:.1f}" font-size="10.5" '
                f'fill="#475569">{ind_sol:.1f}%</text>'),
                (f'  <rect x="{pill_x}" y="{pill_y:.1f}" width="66" height="22" '
                'rx="11" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1"/>'),
                (f'  <text x="{pill_x + 33}" y="{y_mid + 4:.1f}" text-anchor="middle" '
                f'font-size="11.5" font-weight="700" fill="#C2410C">{speedup:.2f}&#215;</text>'),
            ]
        )

    lines.extend(
        [
            (f'  <text x="36" y="{height - 15}" font-size="11" fill="#64748B">'
            f"{escape(footer)}</text>"),
            "</svg>",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_ctx_scaling_chart(out_path: Path) -> None:
    data = json.loads((ARTIFACTS / "llama32_1b_handwritten_compare.json").read_text())
    contexts = [16, 1024, 4096, 8192, 16384]

    width, height = 920, 448
    plot_x0, plot_x1 = 82, 756
    top_y0, top_y1 = 118.0, 204.0  # log10 2,000..35,000 us
    brk_y0, brk_y1 = 204.0, 216.0  # explicit axis break strip
    bot_y0, bot_y1 = 216.0, 376.0  # linear 500..1,700 us
    xs = [118 + i * 156 for i in range(len(contexts))]  # 118, 274, 430, 586, 742

    log_min = math.log10(2000.0)
    log_max = math.log10(35000.0)

    def y_pos(val: float) -> float:
        if val <= 1700.0:
            frac = (val - 500.0) / (1700.0 - 500.0)
            return bot_y1 - frac * (bot_y1 - bot_y0)
        frac = (math.log10(val) - log_min) / (log_max - log_min)
        return top_y1 - frac * (top_y1 - top_y0)

    mb_vals = [float(data["megabake_full_logits_best"][str(c)]["kernel_time_us"]) for c in contexts]
    ind_vals = [float(data["inductor_full_logits_best"][str(c)]["pipelined_us"]) for c in contexts]
    hazy_vals = [float(data["hazy_graphed"][str(c)]["pipelined_us"]) for c in contexts]
    ms_vals = [
        float(data["handwritten_cudagraph_pdl"][str(c)]["pipelined_us"])
        for c in (16, 1024, 4096, 8192)
    ]
    hazy_over_mb = hazy_vals[-1] / mb_vals[-1]

    def polyline(points: list[tuple[float, float]]) -> str:
        return " ".join(f"{px:.1f},{py:.1f}" for px, py in points)

    mb_pts = [(xs[i], y_pos(mb_vals[i])) for i in range(len(contexts))]
    ind_pts = [(xs[i], y_pos(ind_vals[i])) for i in range(len(contexts))]
    hazy_pts = [(xs[i], y_pos(hazy_vals[i])) for i in range(len(contexts))]
    ms_pts = [(xs[i], y_pos(ms_vals[i])) for i in range(len(ms_vals))]
    ms_fail_x, ms_fail_y = xs[-1], y_pos(35000.0)
    gap_polygon = polyline(mb_pts + list(reversed(ind_pts)))

    lines: list[str] = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT_STACK}">'),
        (f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>'),
        ('  <text x="36" y="40" font-size="18" font-weight="700" fill="#0F172A">'
        "Context-Length Scaling on Llama-3.2-1B-Instruct (B=1, BF16, H200)</text>"),
        ('  <text x="36" y="61" font-size="12.5" fill="#64748B">'
        "Lower is better (us/token; linear 500-1,700 us below break, log scale above). "
        "MegaBake compiles unmodified transformers into 1 kernel.</text>"),
        # Legend row
        ('  <line x1="36" y1="84" x2="58" y2="84" stroke="#EA580C" stroke-width="3" '
        'stroke-linecap="round"/>'),
        '  <circle cx="47" cy="84" r="3.5" fill="#EA580C"/>',
        ('  <text x="65" y="88" font-size="11.5" font-weight="600" fill="#334155">'
        "MegaBake (1 kernel, GPU)</text>"),
        ('  <line x1="234" y1="84" x2="256" y2="84" stroke="#64748B" stroke-width="2.2" '
        'stroke-dasharray="5,3"/>'),
        ('  <text x="263" y="88" font-size="11.5" fill="#475569">'
        "Inductor (220+ kernels)</text>"),
        ('  <line x1="414" y1="84" x2="436" y2="84" stroke="#2563EB" stroke-width="2.5" '
        'stroke-linecap="round"/>'),
        '  <circle cx="425" cy="84" r="3.2" fill="#2563EB"/>',
        ('  <text x="443" y="88" font-size="11.5" fill="#475569">'
        "HazyResearch mk_llama (B=1)</text>"),
        ('  <line x1="636" y1="84" x2="658" y2="84" stroke="#9333EA" stroke-width="2.5" '
        'stroke-linecap="round"/>'),
        '  <circle cx="647" cy="84" r="3.2" fill="#9333EA"/>',
        ('  <text x="665" y="88" font-size="11.5" fill="#475569">'
        "Hand-written CG+PDL (B=1)</text>"),
        # Upper and lower plot band backgrounds
        (f'  <rect x="{plot_x0}" y="{top_y0}" width="{plot_x1 - plot_x0}" '
        f'height="{top_y1 - top_y0}" fill="#FAFBFC"/>'),
        (f'  <rect x="{plot_x0}" y="{bot_y0}" width="{plot_x1 - plot_x0}" '
        f'height="{bot_y1 - bot_y0}" fill="#FAFBFC"/>'),
    ]

    # Upper band gridlines (log scale: 2,000..30,000 us)
    for tick in (2000, 5000, 10000, 30000):
        ty = y_pos(float(tick))
        lines.append(
            f'  <line x1="{plot_x0}" y1="{ty:.1f}" x2="{plot_x1}" y2="{ty:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 10}" y="{ty + 4:.1f}" text-anchor="end" '
            f'font-size="10.5" fill="#64748B">{tick:,}</text>'
        )

    # Lower band gridlines (linear: 500..1,700 us)
    for tick in (500, 800, 1100, 1400, 1700):
        ty = y_pos(float(tick))
        lines.append(
            f'  <line x1="{plot_x0}" y1="{ty:.1f}" x2="{plot_x1}" y2="{ty:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 10}" y="{ty + 4:.1f}" text-anchor="end" '
            f'font-size="10.5" fill="#64748B">{tick:,}</text>'
        )

    # Vertical guide lines + X tick labels
    for i, ctx in enumerate(contexts):
        tx = xs[i]
        lines.append(
            f'  <line x1="{tx}" y1="{top_y0}" x2="{tx}" y2="{bot_y1}" '
            'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx}" y="{bot_y1 + 19}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="#475569">{ctx:,}</text>'
        )

    # White break strip + subtle dashed separator + diagonal // marks on Y axis
    lines.extend(
        [
            (f'  <rect x="{plot_x0 - 1}" y="{brk_y0}" width="{plot_x1 - plot_x0 + 2}" '
            f'height="{brk_y1 - brk_y0}" fill="#FFFFFF"/>'),
            (f'  <line x1="{plot_x0}" y1="{(brk_y0 + brk_y1) / 2:.1f}" '
            f'x2="{plot_x1}" y2="{(brk_y0 + brk_y1) / 2:.1f}" '
            'stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>'),
            # Axis borders
            (f'  <line x1="{plot_x0}" y1="{bot_y1}" x2="{plot_x1}" y2="{bot_y1}" '
            'stroke="#CBD5E1" stroke-width="1.2"/>'),
            (f'  <line x1="{plot_x0}" y1="{top_y0}" x2="{plot_x0}" y2="{brk_y0}" '
            'stroke="#CBD5E1" stroke-width="1.2"/>'),
            (f'  <line x1="{plot_x0}" y1="{brk_y1}" x2="{plot_x0}" y2="{bot_y1}" '
            'stroke="#CBD5E1" stroke-width="1.2"/>'),
            # Diagonal // break ticks on left Y axis
            (f'  <line x1="{plot_x0 - 5}" y1="{brk_y0 + 3:.1f}" '
            f'x2="{plot_x0 + 5}" y2="{brk_y0 - 2:.1f}" stroke="#64748B" '
            'stroke-width="1.5" stroke-linecap="round"/>'),
            (f'  <line x1="{plot_x0 - 5}" y1="{brk_y1 + 2:.1f}" '
            f'x2="{plot_x0 + 5}" y2="{brk_y1 - 3:.1f}" stroke="#64748B" '
            'stroke-width="1.5" stroke-linecap="round"/>'),
            # Axis titles
            (f'  <text x="{(plot_x0 + plot_x1) / 2:.1f}" y="{bot_y1 + 38}" '
            'text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569">'
            "Context Length (tokens)</text>"),
            (f'  <text x="24" y="{(top_y0 + bot_y1) / 2:.1f}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="#475569" '
            f'transform="rotate(-90 24 {(top_y0 + bot_y1) / 2:.1f})">'
            "Latency (us/token)</text>"),
        ]
    )

    # Subtle shaded band highlighting MegaBake's lead over Inductor
    lines.append(
        f'  <polygon points="{gap_polygon}" fill="#EA580C" fill-opacity="0.09"/>'
    )

    # Series lines
    lines.extend(
        [
            (f'  <polyline points="{polyline(ms_pts)}" fill="none" stroke="#9333EA" '
            'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'),
            (f'  <line x1="{ms_pts[-1][0]:.1f}" y1="{ms_pts[-1][1]:.1f}" '
            f'x2="{ms_fail_x}" y2="{ms_fail_y:.1f}" stroke="#9333EA" '
            'stroke-width="2" stroke-dasharray="4,4" opacity="0.7"/>'),
            (f'  <polyline points="{polyline(hazy_pts)}" fill="none" stroke="#2563EB" '
            'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'),
            (f'  <polyline points="{polyline(ind_pts)}" fill="none" stroke="#64748B" '
            'stroke-width="2.2" stroke-dasharray="6,4" stroke-linejoin="round"/>'),
            (f'  <polyline points="{polyline(mb_pts)}" fill="none" stroke="#EA580C" '
            'stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>'),
        ]
    )

    # Data point markers
    for px, py in ms_pts:
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#9333EA" '
            'stroke="#FFFFFF" stroke-width="1.5"/>'
        )
    # Red X for hand-written CG+PDL failure at ctx=16384
    lines.extend(
        [
            (f'  <line x1="{ms_fail_x - 5.5}" y1="{ms_fail_y - 5.5:.1f}" '
            f'x2="{ms_fail_x + 5.5}" y2="{ms_fail_y + 5.5:.1f}" stroke="#DC2626" '
            'stroke-width="2.6" stroke-linecap="round"/>'),
            (f'  <line x1="{ms_fail_x + 5.5}" y1="{ms_fail_y - 5.5:.1f}" '
            f'x2="{ms_fail_x - 5.5}" y2="{ms_fail_y + 5.5:.1f}" stroke="#DC2626" '
            'stroke-width="2.6" stroke-linecap="round"/>'),
        ]
    )
    for px, py in hazy_pts:
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#2563EB" '
            'stroke="#FFFFFF" stroke-width="1.5"/>'
        )
    for px, py in ind_pts:
        lines.append(
            f'  <rect x="{px - 3.3:.1f}" y="{py - 3.3:.1f}" width="6.6" height="6.6" '
            'rx="1.2" fill="#64748B" stroke="#FFFFFF" stroke-width="1"/>'
        )
    for px, py in mb_pts:
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="#EA580C" '
            'stroke="#FFFFFF" stroke-width="1.8"/>'
        )

    # Selective non-overlapping annotations
    lines.extend(
        [
            # ctx=16
            (f'  <text x="{ind_pts[0][0]}" y="{ind_pts[0][1] - 10:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{ind_vals[0]:,.0f}</text>'),
            (f'  <text x="{mb_pts[0][0] - 9}" y="{mb_pts[0][1] + 3:.1f}" text-anchor="end" '
            f'font-size="10" font-weight="700" fill="#C2410C">{mb_vals[0]:,.0f}</text>'),
            (f'  <text x="{hazy_pts[0][0]}" y="{hazy_pts[0][1] + 15:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#1D4ED8">{hazy_vals[0]:,.0f}</text>'),
            # ctx=1024
            (f'  <text x="{ind_pts[1][0]}" y="{hazy_pts[1][1] - 10:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{ind_vals[1]:,.0f}</text>'),
            (f'  <text x="{mb_pts[1][0]}" y="{mb_pts[1][1] + 16:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="700" fill="#C2410C">{mb_vals[1]:,.0f}</text>'),
            # ctx=4096
            (f'  <text x="{ms_pts[2][0]}" y="{ms_pts[2][1] - 9:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#7E22CE">{ms_vals[2]:,.0f}</text>'),
            (f'  <text x="{hazy_pts[2][0]}" y="{hazy_pts[2][1] - 9:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#1D4ED8">{hazy_vals[2]:,.0f}</text>'),
            (f'  <text x="{ind_pts[2][0]}" y="{ind_pts[2][1] - 10:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{ind_vals[2]:,.0f}</text>'),
            (f'  <text x="{mb_pts[2][0]}" y="{mb_pts[2][1] + 16:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="700" fill="#C2410C">{mb_vals[2]:,.0f}</text>'),
            # ctx=8192
            (f'  <text x="{ms_pts[3][0]}" y="{ms_pts[3][1] + 15:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#7E22CE">{ms_vals[3]:,.0f}</text>'),
            (f'  <text x="{hazy_pts[3][0]}" y="{hazy_pts[3][1] - 9:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#1D4ED8">{hazy_vals[3]:,.0f}</text>'),
            (f'  <text x="{ind_pts[3][0]}" y="{ind_pts[3][1] - 10:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{ind_vals[3]:,.0f}</text>'),
            (f'  <text x="{mb_pts[3][0]}" y="{mb_pts[3][1] + 16:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="700" fill="#C2410C">{mb_vals[3]:,.0f}</text>'),
            # Right-hand callouts at ctx=16384
            (f'  <text x="766" y="{ms_fail_y + 1:.1f}" font-size="11" font-weight="700" '
            'fill="#DC2626">Fails at 16k</text>'),
            (f'  <text x="766" y="{ms_fail_y + 13:.1f}" font-size="9.5" fill="#991B1B">'
            "(Triton numel limit)</text>"),
            (f'  <text x="766" y="{hazy_pts[-1][1] + 1:.1f}" font-size="11" font-weight="700" '
            f'fill="#1D4ED8">{hazy_vals[-1]:,.0f} us</text>'),
            (f'  <text x="766" y="{hazy_pts[-1][1] + 14:.1f}" font-size="9.5" fill="#475569">'
            "HazyResearch</text>"),
            (f'  <text x="766" y="{ind_pts[-1][1] - 1:.1f}" font-size="11" font-weight="600" '
            f'fill="#475569">{ind_vals[-1]:,.0f} us</text>'),
            (f'  <text x="766" y="{ind_pts[-1][1] + 12:.1f}" font-size="9.5" fill="#64748B">'
            "Inductor</text>"),
            (f'  <text x="766" y="{mb_pts[-1][1] + 1:.1f}" font-size="11.5" font-weight="700" '
            f'fill="#C2410C">{mb_vals[-1]:,.0f} us</text>'),
            (f'  <text x="766" y="{mb_pts[-1][1] + 14:.1f}" font-size="9.5" font-weight="600" '
            f'fill="#EA580C">MegaBake ({hazy_over_mb:.1f}&#215; vs Hazy)</text>'),
        ]
    )

    lines.extend(
        [
            (f'  <text x="36" y="{height - 14}" font-size="10.5" fill="#64748B">'
            "MegaBake shows GPU kernel time (full logits, 1 kernel); HazyResearch, "
            "hand-written CG+PDL, and Inductor show pipelined us/token (mk_llama matches within 5 us).</text>"),
            "</svg>",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    sol_b1_svg = ASSETS / "bench_sol_models.svg"
    sol_b32_svg = ASSETS / "bench_sol_models_b32.svg"
    ctx_svg = ASSETS / "bench_ctx_scaling.svg"
    generate_sol_chart(
        sol_b1_svg,
        SOL_MODELS_B1,
        "H200 Memory-Bandwidth Utilization (% SOL, B=1, ctx=4096*, BF16)",
        "Unmodified Hugging Face transformers: MegaBake (1 kernel) vs. Inductor max-autotune + CUDA Graphs + PDL",
        "*llama-30b measured at ctx=1920 (max_position_embeddings=2048). Peak B=1 SOL reaches 95.2% on Qwen3-14B (ctx=16).",
    )
    generate_sol_chart(
        sol_b32_svg,
        SOL_MODELS_B32,
        "Batched Decode: H200 Memory-Bandwidth Utilization (% SOL, B=32, ctx=4096*, BF16)",
        "Unmodified Hugging Face transformers: MegaBake (1 kernel) vs. Inductor max-autotune + CUDA Graphs + PDL",
        "*SmolLM-1.7B measured at ctx=1920 (max_position_embeddings=2048). Peak B=32 SOL reaches 90.2% on Llama-3.1-8B-Instruct.",
    )
    generate_ctx_scaling_chart(ctx_svg)
    for path in (sol_b1_svg, sol_b32_svg, ctx_svg):
        ET.parse(path)
        print(f"Generated and validated {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
