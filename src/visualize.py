from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import altair as alt
import torch

from hyperparameters import as_float, is_int

_CHIP_PALETTE = (
    ("rgba(59, 130, 246, 0.16)", "rgba(59, 130, 246, 0.45)"),
    ("rgba(16, 185, 129, 0.16)", "rgba(16, 185, 129, 0.45)"),
    ("rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.45)"),
    ("rgba(168, 85, 247, 0.16)", "rgba(168, 85, 247, 0.45)"),
    ("rgba(236, 72, 153, 0.16)", "rgba(236, 72, 153, 0.45)"),
    ("rgba(14, 165, 233, 0.16)", "rgba(14, 165, 233, 0.45)"),
)


def _opt_round(val: object, ndigits: int) -> float | None:
    num = as_float(val)
    return round(num, ndigits) if num is not None else None


def _compact_token_label(piece: str) -> str:
    if piece == "":
        return "∅"
    return (
        piece.replace("\n", "↵").replace("\r", "␍").replace("\t", "⇥").replace(" ", "␣")
    )


def format_leaderboard(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format checkpoint leaderboard records into table-ready row dicts."""
    return [
        {
            "Checkpoint": run["name"],
            "Stage": run.get("stage", "pretrain"),
            "Corpus": run["corpus"],
            "Arch": run["arch"],
            "Tokenizer": run["tokenizer"],
            "Params (M)": _opt_round(run.get("params_m"), 2),
            "Val Loss": _opt_round(run.get("val_loss"), 4),
            "Val BPB": _opt_round(run.get("val_bpb"), 3),
            "Reward": _opt_round(run.get("reward"), 3),
            "Iters": run.get("max_iters"),
        }
        for run in runs
    ]


def _line_chart(
    rows: list[dict[str, Any]],
    *,
    x_title: str,
    y_field: str,
    y_title: str,
    y_scale: alt.Scale,
    series_field: str,
    series_title: str,
    series_scale: alt.Scale | None,
    value_label: str,
    value_fmt: str,
    extra_tooltips: tuple[tuple[str, str, str], ...],
    title: str,
) -> alt.Chart:
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("step:Q", title="Step", format=",d"),
        alt.Tooltip(f"{series_field}:N", title=series_title),
        alt.Tooltip(f"{y_field}:Q", title=value_label, format=value_fmt),
        *[
            alt.Tooltip(f"{field}:Q", title=label, format=fmt)
            for field, label, fmt in extra_tooltips
            if any(row.get(field) is not None for row in rows)
        ],
    ]
    color = (
        alt.Color(f"{series_field}:N", title=series_title, scale=series_scale)
        if series_scale is not None
        else alt.Color(f"{series_field}:N", title=series_title)
    )
    chart: Any = alt.Chart(alt.Data(values=rows))
    return (
        chart.mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X("step:Q", title=x_title),
            y=alt.Y(f"{y_field}:Q", title=y_title, scale=y_scale),
            color=color,
            tooltip=tooltips,
        )
        .properties(title=title, width="container", height=280)
        .interactive()
    )


def loss_curve_chart(
    history: list[dict[str, Any]],
    title: str = "Training & Validation Loss",
) -> alt.Chart:
    """Build an interactive Altair train/val loss curve from saved history entries."""
    if not history:
        raise ValueError("Cannot build loss curve from empty history")

    rows: list[dict[str, Any]] = []
    for entry in history:
        base = {
            "step": int(entry["step"]),
            "val_bpb": entry.get("val_bpb"),
            "lr": entry.get("lr"),
            "grad_norm": entry.get("grad_norm"),
            "tok_per_s": entry.get("tok_per_s"),
        }
        rows.append({**base, "split": "Train", "loss": float(entry["train_loss"])})
        rows.append({**base, "split": "Val", "loss": float(entry["val_loss"])})

    return _line_chart(
        rows,
        x_title="Training Step",
        y_field="loss",
        y_title="Cross-Entropy Loss",
        y_scale=alt.Scale(zero=False),
        series_field="split",
        series_title="Split",
        series_scale=alt.Scale(domain=["Train", "Val"], range=["#2563eb", "#f97316"]),
        value_label="Loss",
        value_fmt=".4f",
        extra_tooltips=(
            ("val_bpb", "Val BPB", ".3f"),
            ("lr", "LR", ".2e"),
            ("grad_norm", "Grad Norm", ".3f"),
            ("tok_per_s", "tok/s", ",.0f"),
        ),
        title=title,
    )


def rl_metrics_chart(history: list[dict[str, Any]]) -> alt.Chart:
    """Build an interactive Altair chart of RL reward, structure, and rhyme metrics."""
    if not history:
        raise ValueError("Cannot build RL chart from empty history")

    metric_labels = (
        ("reward", "Reward"),
        ("clean_stop_rate", "Clean Stop"),
        ("two_line_rate", "2-Line"),
        ("rhyme_rate", "Rhyme"),
    )
    rows = [
        {
            "step": int(entry["step"]),
            "kl": entry.get("kl"),
            "lr": entry.get("lr"),
            "metric": label,
            "value": float(entry[key]),
        }
        for entry in history
        for key, label in metric_labels
        if entry.get(key) is not None
    ]
    if not rows:
        raise ValueError("No RL metrics found in history")

    return _line_chart(
        rows,
        x_title="RL Step",
        y_field="value",
        y_title="Score / Rate",
        y_scale=alt.Scale(domain=[0, 1]),
        series_field="metric",
        series_title="Metric",
        series_scale=None,
        value_label="Score",
        value_fmt=".3f",
        extra_tooltips=(("kl", "KL", ".4f"), ("lr", "LR", ".2e")),
        title="RL Couplet Reward & Rubric Breakdown",
    )


def token_chips_html(pieces: list[tuple[int, str]]) -> str:
    """Render colored, HTML-escaped token chips with visible whitespace markers."""
    n_tokens = len(pieces)
    n_chars = sum(len(piece) for _, piece in pieces)
    ratio = (n_chars / n_tokens) if n_tokens else 0.0

    parts: list[str] = [
        (
            '<div style="font-family: var(--monospace-font, ui-monospace, SFMono-Regular, Menlo, monospace); '
            'line-height: 2.1; padding: 10px 12px; border-radius: 8px; border: 1px solid rgba(128,128,128,0.25);">'
        )
    ]
    for idx, (tid, piece) in enumerate(pieces):
        bg, border = _CHIP_PALETTE[idx % len(_CHIP_PALETTE)]
        label = html.escape(_compact_token_label(piece))
        tip = html.escape(f"pos={idx} | id={tid} | {piece!r}", quote=True)
        parts.append(
            f'<span title="{tip}" style="display: inline-block; margin: 2px 3px 2px 0; '
            f"padding: 1px 6px; border-radius: 5px; background: {bg}; "
            f'border: 1px solid {border}; font-size: 0.9em;">{label}'
            f'<sub style="opacity: 0.65; margin-left: 4px; font-size: 0.72em;">{tid}</sub>'
            "</span>"
        )
        if piece.endswith("\n"):
            parts.append("<br/>")
    parts.append(
        f'<div style="margin-top: 8px; font-size: 0.85em; opacity: 0.75;">'
        f"{n_tokens:,} tokens · {n_chars:,} chars ({ratio:.2f} chars/token)</div></div>"
    )
    return "".join(parts)


def next_token_chart(
    top_tokens: list[tuple[int, float]],
    decode: Callable[[list[int]], str],
) -> alt.Chart:
    """Build a horizontal Altair probability bar chart for candidate next tokens."""
    rows = []
    ordered_labels: list[str] = []
    for tid, prob in top_tokens:
        raw = decode([tid])
        label = f"{_compact_token_label(raw)} ({tid})"
        ordered_labels.append(label)
        rows.append(
            {
                "token": label,
                "token_id": tid,
                "raw": repr(raw),
                "probability": float(prob),
                "pct": float(prob) * 100.0,
            }
        )

    chart: Any = alt.Chart(alt.Data(values=rows))
    return (
        chart.mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("pct:Q", title="Probability (%)", scale=alt.Scale(domainMin=0)),
            y=alt.Y("token:N", sort=ordered_labels, title=None),
            color=alt.Color("pct:Q", legend=None, scale=alt.Scale(scheme="blues")),
            tooltip=[
                alt.Tooltip("token_id:Q", title="Token ID", format="d"),
                alt.Tooltip("raw:N", title="Text"),
                alt.Tooltip("pct:Q", title="Prob (%)", format=".2f"),
            ],
        )
        .properties(
            title="Next-Token Probability Distribution",
            width="container",
            height=max(180, len(rows) * 26),
        )
    )


def attention_heatmap_chart(
    attn_weights: torch.Tensor,
    pieces: list[tuple[int, str]],
    head_idx: int,
    max_tokens: int = 32,
) -> alt.Chart:
    """Build an Altair causal attention heatmap for one head over recent tokens."""
    if not is_int(max_tokens) or max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens!r}")
    if attn_weights.ndim != 3 or attn_weights.size(1) != attn_weights.size(2):
        raise ValueError(
            f"Expected attention weights of shape (n_head, T, T), got {tuple(attn_weights.shape)}"
        )
    if not 0 <= head_idx < attn_weights.size(0):
        raise ValueError(
            f"head_idx {head_idx} out of range [0, {attn_weights.size(0)})"
        )

    seq_len = int(attn_weights.size(1))
    used_pieces = pieces[-seq_len:]
    if len(used_pieces) != seq_len:
        raise ValueError(f"Expected at least {seq_len} token pieces, got {len(pieces)}")

    mat = attn_weights[head_idx]
    if seq_len > max_tokens:
        mat = mat[-max_tokens:, -max_tokens:]
        used_pieces = used_pieces[-max_tokens:]

    labels = [
        f"{idx}: {_compact_token_label(piece)}"
        for idx, (_, piece) in enumerate(used_pieces)
    ]
    mat_list = mat.detach().float().cpu().tolist()
    rows = [
        {
            "query": labels[q_i],
            "key": labels[k_i],
            "weight": float(mat_list[q_i][k_i]),
        }
        for q_i in range(len(labels))
        for k_i in range(len(labels))
    ]
    side = min(560, max(240, len(labels) * 28))
    chart: Any = alt.Chart(alt.Data(values=rows))
    return (
        chart.mark_rect()
        .encode(
            x=alt.X("key:N", sort=labels, title="Attends To (Key Token)"),
            y=alt.Y("query:N", sort=labels, title="Query Token"),
            color=alt.Color(
                "weight:Q", title="Weight", scale=alt.Scale(scheme="viridis")
            ),
            tooltip=[
                alt.Tooltip("query:N", title="Query"),
                alt.Tooltip("key:N", title="Key"),
                alt.Tooltip("weight:Q", title="Weight", format=".4f"),
            ],
        )
        .properties(
            title=f"Attention Head {head_idx} (last {len(labels)} tokens)",
            width=side,
            height=side,
        )
    )
