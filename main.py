import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", sql_output="native")

with app.setup:
    import html
    import time
    from pathlib import Path

    import marimo as mo
    import torch

    from checkpoint import list_checkpoints, load_checkpoint
    from hyperparameters import (
        TrainConfig,
        as_float,
        autocast_context,
        eval_mode,
    )
    from sample import SampleConfig, encode_prompt, sample_with_stats
    from tokenizer import load_tokenizer, prepare_tokens
    from train import ensure_checkpoint
    from visualize import (
        attention_heatmap_chart,
        format_leaderboard,
        loss_curve_chart,
        next_token_chart,
        rl_metrics_chart,
        token_chips_html,
    )

    def sampling_limits(
        topk_slider: mo.ui.slider, topp_slider: mo.ui.slider
    ) -> tuple[int | None, float | None]:
        top_k = None if int(topk_slider.value) == 0 else int(topk_slider.value)
        top_p = None if float(topp_slider.value) >= 1.0 else float(topp_slider.value)
        return top_k, top_p


@app.cell
def _():
    # Hardware-aware defaults for cpu, mps, or cuda (override any field as needed)
    config = TrainConfig.auto()
    config
    return (config,)


@app.cell
def _(config):
    overwrite_tokens = False
    token_dir = prepare_tokens(config, overwrite=overwrite_tokens)
    return (token_dir,)


@app.cell
def _(config, token_dir):
    _ = token_dir
    overwrite_training = False
    checkpoint_dir = ensure_checkpoint(config, overwrite=overwrite_training)
    return (checkpoint_dir,)


@app.cell
def _(checkpoint_dir, config):
    runs = list_checkpoints(config.data_path)

    def _run_label(run: dict[str, object]) -> str:
        stage = str(run.get("stage", "pretrain"))
        if stage == "rl" and (val := as_float(run.get("reward"))) is not None:
            return f"[{stage}] {run['name']} (reward={val:.3f})"
        if stage == "sft" and (val := as_float(run.get("val_loss"))) is not None:
            return f"[{stage}] {run['name']} (val_loss={val:.4f})"
        if (val := as_float(run.get("val_bpb"))) is not None:
            return f"[{stage}] {run['name']} (val_bpb={val:.3f})"
        return f"[{stage}] {run['name']}"

    run_options = {_run_label(run): str(run["path"]) for run in runs}
    if not run_options:
        run_options = {checkpoint_dir.name: str(checkpoint_dir)}

    default_label = next(
        (label for label, path in run_options.items() if Path(path) == checkpoint_dir),
        next(iter(run_options)),
    )
    ckpt_picker = mo.ui.dropdown(
        options=run_options,
        value=default_label,
        label="Active checkpoint",
        full_width=True,
    )
    leaderboard = mo.ui.table(
        format_leaderboard(runs),
        selection=None,
        pagination=False,
        label="Experiment Leaderboard",
    )
    mo.vstack(
        [
            mo.md("### Experiment Leaderboard & Checkpoint Picker"),
            ckpt_picker,
            leaderboard,
        ]
    )
    return (ckpt_picker,)


@app.cell
def _(ckpt_picker, config):
    selected_ckpt = Path(str(ckpt_picker.value))
    ckpt_meta, model = load_checkpoint(selected_ckpt, device=config.device)
    active_tokenizer = load_tokenizer(
        ckpt_meta.meta_path(config.data_path, checkpoint_dir=selected_ckpt)
    )
    stage = ckpt_meta.stage

    def _fmt_num(val: object, fmt: str) -> str:
        num = as_float(val)
        return format(num, fmt) if num is not None else "—"

    tok_label = ckpt_meta.token_dir_name

    if stage == "rl":
        _stat_mid_a = mo.stat(
            value=_fmt_num(ckpt_meta.metrics.get("reward"), ".3f"),
            label="Mean Reward",
            bordered=True,
        )
        _stat_mid_b = mo.stat(
            value=f"{_fmt_num(ckpt_meta.metrics.get('two_line_rate'), '.0%')} / {_fmt_num(ckpt_meta.metrics.get('rhyme_rate'), '.0%')}",
            label="2-Line / Rhyme",
            bordered=True,
        )
    elif stage == "sft":
        _stat_mid_a = mo.stat(
            value=_fmt_num(ckpt_meta.losses.get("val"), ".4f"),
            label="Val Loss (Masked)",
            bordered=True,
        )
        _stat_mid_b = mo.stat(
            value=_fmt_num(ckpt_meta.metrics.get("clean_stop_rate"), ".0%"),
            label="Clean Stop %",
            bordered=True,
        )
    else:
        _stat_mid_a = mo.stat(
            value=_fmt_num(ckpt_meta.losses.get("val"), ".4f"),
            label="Val Loss",
            bordered=True,
        )
        _stat_mid_b = mo.stat(
            value=_fmt_num(ckpt_meta.losses.get("val_bpb"), ".3f"),
            label="Val BPB",
            bordered=True,
        )

    stats = mo.hstack(
        [
            mo.stat(
                value=f"{model.get_num_params() / 1e6:.2f}M",
                label="Parameters",
                bordered=True,
            ),
            _stat_mid_a,
            _stat_mid_b,
            mo.stat(
                value=f"{stage} · {ckpt_meta.model.arch} · {tok_label}",
                label="Stage · Arch · Tokenizer",
                bordered=True,
            ),
        ],
        widths="equal",
    )

    history = ckpt_meta.history
    if history:
        try:
            if stage == "rl":
                curve_view: object = mo.ui.altair_chart(rl_metrics_chart(history))
            elif stage == "sft":
                curve_view = mo.ui.altair_chart(
                    loss_curve_chart(
                        history, title="SFT Masked Train & Validation Loss"
                    )
                )
            else:
                curve_view = mo.ui.altair_chart(loss_curve_chart(history))
        except (KeyError, TypeError, ValueError) as exc:
            curve_view = mo.callout(
                mo.md(f"Could not render training history: {exc}"), kind="warn"
            )
    else:
        curve_view = mo.callout(
            mo.md(
                "No step-by-step training history saved in this checkpoint. "
                "New runs automatically record loss/reward curves for plotting."
            ),
            kind="info",
        )

    mo.vstack([mo.md("### Model Overview & Training Curve"), stats, curve_view])
    return active_tokenizer, model, stage


@app.cell
def _(model, stage):
    speaker_preset = mo.ui.dropdown(
        options={
            "Romeo": "ROMEO:\n",
            "Juliet": "JULIET:\n",
            "Hamlet": "HAMLET:\n",
            "King Lear": "KING LEAR:\n",
            "First Citizen": "First Citizen:\n",
            "First Citizen → All": (
                "First Citizen:\n"
                "Before we proceed any further, hear me speak.\n\n"
                "All:\n"
            ),
            "Newline": "\n",
        },
        value="First Citizen → All" if stage in {"sft", "rl"} else "Romeo",
        label="Speaker preset",
    )
    temp_slider = mo.ui.slider(
        0.0,
        2.0,
        step=0.05,
        value=0.95,
        debounce=True,
        show_value=True,
        label="Temperature (0 = greedy)",
        full_width=True,
    )
    topk_slider = mo.ui.slider(
        0,
        200,
        step=5,
        value=200,
        debounce=True,
        show_value=True,
        label="Top-k (0 = off)",
        full_width=True,
    )
    topp_slider = mo.ui.slider(
        0.1,
        1.0,
        step=0.05,
        value=1.0,
        debounce=True,
        show_value=True,
        label="Top-p (1.0 = off)",
        full_width=True,
    )
    max_tokens_slider = mo.ui.slider(
        20,
        500,
        step=20,
        value=200,
        debounce=True,
        show_value=True,
        label="Max new tokens",
        full_width=True,
    )
    lock_seed = mo.ui.checkbox(value=False, label="Lock seed")
    seed_num = mo.ui.number(
        start=0, stop=999999, step=1, value=42, debounce=True, label="Seed"
    )
    stop_eot_box = mo.ui.checkbox(
        value=stage in {"sft", "rl"}, label="Stop at <|endoftext|>"
    )
    regen_button = mo.ui.button(
        value=0,
        on_click=lambda count: (count or 0) + 1,
        kind="success",
        label="Regenerate",
    )
    layer_picker = mo.ui.dropdown(
        options=[str(i) for i in range(model.config.n_layer)],
        value="0",
        label="Attention layer",
    )
    head_picker = mo.ui.dropdown(
        options=[str(i) for i in range(model.config.n_head)],
        value="0",
        label="Attention head",
    )
    get_tab, set_tab = mo.state("Generate")
    return (
        get_tab,
        head_picker,
        layer_picker,
        lock_seed,
        max_tokens_slider,
        regen_button,
        seed_num,
        set_tab,
        speaker_preset,
        stop_eot_box,
        temp_slider,
        topk_slider,
        topp_slider,
    )


@app.cell
def _(
    lock_seed,
    max_tokens_slider,
    regen_button,
    seed_num,
    speaker_preset,
    stop_eot_box,
    temp_slider,
    topk_slider,
    topp_slider,
):
    prompt_box = mo.ui.text_area(
        value=str(speaker_preset.value),
        rows=3,
        debounce=True,
        full_width=True,
        label="Prompt",
    )
    mo.vstack(
        [
            mo.md("### Interactive Playground & LLM X-Ray"),
            mo.hstack(
                [speaker_preset, lock_seed, seed_num, stop_eot_box, regen_button]
            ),
            prompt_box,
            mo.hstack(
                [temp_slider, topk_slider, topp_slider, max_tokens_slider],
                widths="equal",
            ),
        ]
    )
    return (prompt_box,)


@app.cell
def _(
    active_tokenizer,
    config,
    get_tab,
    lock_seed,
    max_tokens_slider,
    model,
    prompt_box,
    regen_button,
    seed_num,
    stop_eot_box,
    temp_slider,
    topk_slider,
    topp_slider,
):
    _ = regen_button.value
    if get_tab() != "Generate":
        gen_result: dict[str, object] | None = None
    else:
        prompt_text = prompt_box.value or "\n"
        top_k_val, top_p_val = sampling_limits(topk_slider, topp_slider)
        seed_val = (
            int(seed_num.value)
            if lock_seed.value and seed_num.value is not None
            else None
        )

        sample_cfg = SampleConfig(
            start=prompt_text,
            num_samples=1,
            max_new_tokens=int(max_tokens_slider.value),
            temperature=float(temp_slider.value),
            top_k=top_k_val,
            top_p=top_p_val,
            seed=seed_val,
            stop_on_eot=bool(stop_eot_box.value),
        )

        _gen_error: str | None = None
        _gen_output = ""
        _n_generated = 0
        _elapsed = 0.0
        _t0 = time.perf_counter()
        try:
            _results = sample_with_stats(
                config, sample_cfg, model=model, tokenizer=active_tokenizer, quiet=True
            )
            if _results:
                _gen_output, _n_generated = _results[0]
            _elapsed = max(time.perf_counter() - _t0, 1e-9)
        except (OSError, TypeError, ValueError) as exc:
            _gen_error = str(exc)

        gen_result = {
            "text": _gen_output,
            "error": _gen_error,
            "elapsed": _elapsed,
            "n_tokens": _n_generated,
        }
    return (gen_result,)


@app.cell
def _(
    active_tokenizer,
    config,
    get_tab,
    model,
    prompt_box,
    temp_slider,
    topk_slider,
    topp_slider,
):
    if get_tab() != "X-Ray":
        xray_result: dict[str, object] | None = None
    else:
        _raw_prompt = prompt_box.value or "\n"
        _top_k_xray, _top_p_xray = sampling_limits(topk_slider, topp_slider)

        _xray_error: str | None = None
        _pieces: list[tuple[int, str]] = []
        _top_tokens: list[tuple[int, float]] = []
        _attentions: list[torch.Tensor] = []

        try:
            _device = torch.device(config.device)
            _ids, _idx = encode_prompt(active_tokenizer, _raw_prompt, _device)
            _pieces = [(tid, active_tokenizer.decode([tid])) for tid in _ids]
            with (
                eval_mode(model),
                torch.no_grad(),
                autocast_context(_device, config.mixed_precision),
            ):
                _inspected = model.inspect(
                    _idx,
                    temperature=float(temp_slider.value),
                    top_k=_top_k_xray,
                    top_p=_top_p_xray,
                    valid_vocab_size=active_tokenizer.vocab_size,
                    top_n=10,
                    capture_attention=True,
                )
            _top_tokens = _inspected["top_tokens"]
            _attentions = _inspected["attentions"]
        except (OSError, TypeError, ValueError) as exc:
            _xray_error = str(exc)

        xray_result = {
            "error": _xray_error,
            "pieces": _pieces,
            "top_tokens": _top_tokens,
            "attentions": _attentions,
            "decode": active_tokenizer.decode,
        }
    return (xray_result,)


@app.cell
def _(
    gen_result,
    get_tab,
    head_picker,
    layer_picker,
    set_tab,
    xray_result,
):
    if gen_result is None:
        _generate_tab: object = mo.md("*Switch to Generate to run text generation.*")
    elif gen_result["error"] is not None:
        _generate_tab = mo.callout(
            mo.md(f"**Generation error:** {gen_result['error']}"), kind="warn"
        )
    else:
        _elapsed = float(gen_result["elapsed"])
        _n_new = int(gen_result["n_tokens"])
        _timing_line = (
            f"*Generated `{_n_new}` tokens in `{_elapsed:.2f}s` (`{_n_new / _elapsed:.1f}` tok/s)*"
            if _elapsed > 0
            else f"*Generated `{_n_new}` tokens*"
        )
        _escaped = html.escape(str(gen_result["text"]))
        _generate_tab = mo.vstack(
            [
                mo.md(_timing_line),
                mo.Html(
                    f'<pre style="white-space: pre-wrap; margin: 0; padding: 12px; '
                    f"border-radius: 8px; border: 1px solid rgba(128,128,128,0.25); "
                    f'font-family: var(--monospace-font, ui-monospace, monospace);">{_escaped}</pre>'
                ),
            ]
        )

    if xray_result is None:
        _xray_tab: object = mo.md("*Switch to X-Ray to inspect tokens and attention.*")
    elif xray_result["error"] is not None:
        _xray_tab = mo.callout(
            mo.md(f"**X-Ray error:** {xray_result['error']}"), kind="warn"
        )
    else:
        _decode_fn = xray_result["decode"]
        _pieces = xray_result["pieces"]
        _attentions = xray_result["attentions"]
        _xray_parts: list[object] = [
            mo.md("#### 1. Tokenizer Chips"),
            mo.Html(token_chips_html(_pieces)),
            mo.md("#### 2. Next-Token Probabilities (Post-Filter)"),
            mo.ui.altair_chart(next_token_chart(xray_result["top_tokens"], _decode_fn)),
        ]
        if _attentions:
            _layer_idx = min(int(layer_picker.value), len(_attentions) - 1)
            _attn_tensor = _attentions[_layer_idx]
            _head_idx = min(int(head_picker.value), max(0, _attn_tensor.size(0) - 1))
            _xray_parts.extend(
                [
                    mo.md("#### 3. Causal Self-Attention Heatmap"),
                    mo.hstack([layer_picker, head_picker]),
                    mo.ui.altair_chart(
                        attention_heatmap_chart(
                            _attn_tensor, _pieces, head_idx=_head_idx
                        )
                    ),
                ]
            )
        _xray_tab = mo.vstack(_xray_parts)

    mo.ui.tabs(
        {"Generate": _generate_tab, "X-Ray": _xray_tab},
        value=get_tab(),
        on_change=set_tab,
    )
    return


if __name__ == "__main__":
    app.run()
