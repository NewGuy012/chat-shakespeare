from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import altair as alt
import pandas as pd
import torch

_CHIP_PALETTE = (
    ("rgba(59, 130, 246, 0.16)", "rgba(59, 130, 246, 0.45)"),
    ("rgba(16, 185, 129, 0.16)", "rgba(16, 185, 129, 0.45)"),
    ("rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.45)"),
    ("rgba(168, 85, 247, 0.16)", "rgba(168, 85, 247, 0.45)"),
    ("rgba(236, 72, 153, 0.16)", "rgba(236, 72, 153, 0.45)"),
    ("rgba(14, 165, 233, 0.16)", "rgba(14, 165, 233, 0.45)"),
)

_LEADERBOARD_COLS = [
    "Checkpoint",
    "Stage",
    "Corpus",
    "Arch",
    "Tokenizer",
    "Params (M)",
    "Val Loss",
    "Val BPB",
    "Reward",
    "Iters",
]


def _compact_token_label(piece: str) -> str:
    if piece == "":
        return "∅"
    return (
        piece.replace("\n", "↵").replace("\r", "␍").replace("\t", "⇥").replace(" ", "␣")
    )


def format_leaderboard(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Format checkpoint leaderboard records into a clean DataFrame."""
    if not runs:
        return pd.DataFrame(columns=_LEADERBOARD_COLS)

    rows = [
        {
            "Checkpoint": run["name"],
            "Stage": run.get("stage", "pretrain"),
            "Corpus": run["corpus"],
            "Arch": run["arch"],
            "Tokenizer": run["tokenizer"],
            "Params (M)": (
                round(float(run["params_m"]), 2)
                if run.get("params_m") is not None
                else None
            ),
            "Val Loss": (
                round(float(run["val_loss"]), 4)
                if run.get("val_loss") is not None
                else None
            ),
            "Val BPB": (
                round(float(run["val_bpb"]), 3)
                if run.get("val_bpb") is not None
                else None
            ),
            "Reward": (
                round(float(run["reward"]), 3)
                if run.get("reward") is not None
                else None
            ),
            "Iters": run.get("max_iters"),
        }
        for run in runs
    ]
    return pd.DataFrame(rows, columns=_LEADERBOARD_COLS)


def loss_curve_chart(
    history: list[dict[str, Any]],
    title: str = "Training & Validation Loss",
) -> alt.Chart:
    """Build an interactive Altair train/val loss curve from saved history entries."""
    if not history:
        raise ValueError("Cannot build loss curve from empty history")

    rows: list[dict[str, Any]] = []
    for entry in history:
        base_meta = {
            "step": int(entry["step"]),
            "train_loss": float(entry["train_loss"]),
            "val_loss": float(entry["val_loss"]),
            "val_bpb": entry.get("val_bpb"),
            "lr": entry.get("lr"),
            "grad_norm": entry.get("grad_norm"),
            "tok_per_s": entry.get("tok_per_s"),
        }
        rows.append({**base_meta, "split": "Train", "loss": float(entry["train_loss"])})
        rows.append({**base_meta, "split": "Val", "loss": float(entry["val_loss"])})

    df = pd.DataFrame(rows)
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("step:Q", title="Step", format=",d"),
        alt.Tooltip("split:N", title="Split"),
        alt.Tooltip("loss:Q", title="Loss", format=".4f"),
    ]
    if df["val_bpb"].notna().any():
        tooltips.append(alt.Tooltip("val_bpb:Q", title="Val BPB", format=".3f"))
    if df["lr"].notna().any():
        tooltips.append(alt.Tooltip("lr:Q", title="LR", format=".2e"))
    if df["grad_norm"].notna().any():
        tooltips.append(alt.Tooltip("grad_norm:Q", title="Grad Norm", format=".3f"))
    if df["tok_per_s"].notna().any():
        tooltips.append(alt.Tooltip("tok_per_s:Q", title="tok/s", format=",.0f"))

    chart: Any = alt.Chart(df)
    return (
        chart.mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X("step:Q", title="Training Step"),
            y=alt.Y("loss:Q", title="Cross-Entropy Loss", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "split:N",
                title="Split",
                scale=alt.Scale(domain=["Train", "Val"], range=["#2563eb", "#f97316"]),
            ),
            tooltip=tooltips,
        )
        .properties(title=title, width="container", height=280)
        .interactive()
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
    rows: list[dict[str, Any]] = []
    for entry in history:
        meta = {
            "step": int(entry["step"]),
            "kl": entry.get("kl"),
            "lr": entry.get("lr"),
        }
        for key, label in metric_labels:
            if key in entry and entry[key] is not None:
                rows.append({**meta, "metric": label, "value": float(entry[key])})

    if not rows:
        raise ValueError("No RL metrics found in history")

    df = pd.DataFrame(rows)
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("step:Q", title="Step", format=",d"),
        alt.Tooltip("metric:N", title="Metric"),
        alt.Tooltip("value:Q", title="Score", format=".3f"),
    ]
    if df["kl"].notna().any():
        tooltips.append(alt.Tooltip("kl:Q", title="KL", format=".4f"))
    if df["lr"].notna().any():
        tooltips.append(alt.Tooltip("lr:Q", title="LR", format=".2e"))

    chart: Any = alt.Chart(df)
    return (
        chart.mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X("step:Q", title="RL Step"),
            y=alt.Y("value:Q", title="Score / Rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", title="Metric"),
            tooltip=tooltips,
        )
        .properties(
            title="RL Couplet Reward & Rubric Breakdown",
            width="container",
            height=280,
        )
        .interactive()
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

    df = pd.DataFrame(rows, columns=["token", "token_id", "raw", "probability", "pct"])
    chart: Any = alt.Chart(df)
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
    df = pd.DataFrame(rows, columns=["query", "key", "weight"])
    side = min(560, max(240, len(labels) * 28))
    chart: Any = alt.Chart(df)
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
