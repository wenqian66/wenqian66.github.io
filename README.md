# Personal website (local preview)

Astro 7 + TypeScript, React 19 islands, and Tailwind CSS 4. Static output.

| Route | Page |
|---|---|
| `/` | Home: introduction and featured work |
| `/projects/` | Project index |
| `/projects/ai-infra/` | AI Inference Deployment Agent overview and calculator entry |
| `/tools/fit-calculator/` | Fit Calculator (React island) |
| `/about/` | About (placeholder until real details are ready) |

The Fit Calculator calls the separate FastAPI service in the `ai_infra_agent`
repository (`fit_service/`). The browser only displays service results; it
never recalculates estimator values.

## Run locally

1. Start the service, from the `ai_infra_agent` repository root:

   ```bash
   fit_service/.venv/bin/uvicorn fit_service.app:app --host 127.0.0.1 --port 8000
   ```

2. Start the site, from this directory:

   ```bash
   npm install
   ```

   ```bash
   npm run dev
   ```

3. Open http://127.0.0.1:4321/tools/fit-calculator/

`PUBLIC_FIT_API_BASE` in `.env` points the site at the service; the default
is `http://127.0.0.1:8000` (see `.env.example`). The service's
`FIT_ALLOWED_ORIGINS` must include the site's origin.

Other commands:

- `npm run check`: type-checks the project.
- `npm run build`: writes the static site to `dist/`.
- `npm run preview`: serves the built site.

Astro telemetry is disabled in every script.

## Calculator flow

1. Enter a public Hugging Face model id (`owner/name`), or use the Qwen2.5-7B example.
2. Choose **Load model**. The service pins the revision to a commit and reads the model's config and checkpoint headers. Loading a model for the first time can take up to a minute; no weights are downloaded. The right side then shows the model structure.
3. Enter your available VRAM, the max context length and the max concurrent requests, then estimate.
4. **Advanced settings** (collapsed) shows the revision, runtime dtype, KV cache dtype and max batched tokens, with the number of overrides. Each setting shows what it controls, the last resolved value and where it came from (you, model configuration, engine rule or fixed profile), and which components it can change. The choices are the service's probed options for the loaded model; **Use automatic** restores the default. Hardware, engine and parallelism are fixed.
5. Read the overview: modeled amount, your budget, what is not included, and each component's amount or Unknown.
6. Select a component in the summary. The full-width **calculation playground** below draws how that component is obtained, from the returned evidence. Select any bar, block or node to see its values, the calculation step with the returned numbers substituted, and the estimator function behind it:
   - **Weights:** checkpoint files → stored tensor bytes → each loading adjustment → runtime weights, with "=" only when the returned parts add up exactly. MXFP4 checkpoints show non-expert bytes, expert bytes at checkpoint and padded dimensions, the padded matrix extent, and resident versus per-token experts. Quantized checkpoints show the per-module records by status.
   - **KV cache:** layers colored by cache group (with the feed-forward type per layer), the selected group's token capacity (full context or the sliding-window retention bound), then blocks per request → pool blocks → bytes per block → result. The pool picture and pool → block → page inspection are in a disclosure.
   - **Activation:** rule estimates, per-layer feed-forward stages, the in-layer peak as the largest candidate (the residual lower bound is the only sum), then the larger of that and logits.
   - **Engine buffers / CUDA graph:** counted rules with bars, 0 B results, skipped and unresolved rules, and not-modeled items without area; CUDA graph stays Unknown.
7. After a recalculation, changed values show "was …" in the canvases and **What changed** lists the returned before/after evidence.
8. **What's missing** lists the coverage gaps. **Technical details** holds every returned field.

Unsupported models are refused with a specific reason, for example gated, GGUF, multimodal, Mamba-style state, mixed KV pages, or a quantization method the engine does not register.

## Calculator states

- **Profile loading.**
- **Service unreachable:** "Estimate unavailable" with Retry. No numbers are shown; a previous result stays visible and is labelled as previous.
- **Field validation errors:** caught in the client and by the server's 422 response.
- **Estimating / recalculating:** the previous result stays visible, marked stale, until the new one succeeds.
- **Partial estimate:** the budget result (within or exceeds) is shown separately from completeness, in neutral styling.
- **Stale result:** shown after any input edit, including a model or revision change. Estimating is disabled until the model is reloaded.
- **Pending edits:** while inputs differ from the shown result, components (and structure parts) that the edited inputs can change are marked "may change", from the service's `affects` lists. Budget-only edits change nothing but the budget line.
- **Changed values:** after a successful recalculation for the same model, revision, engine, hardware and estimator identity, components whose returned value changed are marked with the previous value, and **What changed** lists the returned before/after evidence (resolved settings, KV calculation values, rule estimates).
- **Overrides on a new model:** an override the newly loaded model does not accept is set back to automatic, with a note.

The layout stacks the form above the result on mobile, and uses two columns from the `lg` breakpoint up. Every selectable element is an ordinary button with `aria-pressed`, usable by keyboard and touch.
