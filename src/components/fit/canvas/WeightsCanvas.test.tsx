// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { EstimateResponse } from "../../../lib/fitApi";
import ModelCard from "../ModelCard";
import WeightsCanvas from "./WeightsCanvas";

afterEach(cleanup);

const steps = {
  dtype_conversion: { status: "modeled", note: "runtime dtype applied" },
  tp_sharding: { status: "not_applicable", note: "TP=1" },
  quant_transforms: { status: "not_applicable", note: "unquantized" },
  model_specific_loading: { status: "modeled", note: "pinned rules" },
  registered_buffers: { status: "not_modeled", note: "buffer coverage unknown" },
};

function response(kind: "per-tensor" | "mxfp4"): EstimateResponse {
  const mxfp4 = kind === "mxfp4";
  const gaps = mxfp4
    ? [
        { id: "dtype_conversion", label: "Dtype conversion", class: "blocking" as const },
        { id: "quant_transforms", label: "Quantization transforms", class: "blocking" as const },
        { id: "registered_buffers", label: "Registered buffers", class: "blocking" as const },
        { id: "moe_backend_conditional:experts", label: "MoE backend selection", class: "blocking" as const },
      ]
    : [];
  const weights = {
    path: mxfp4 ? "checkpoint_bytes" : "unquantized_per_tensor",
    path_description: mxfp4 ? "MXFP4 runtime layout" : "Per-tensor runtime estimate",
    method: mxfp4 ? "runtime_weight_estimate_marlin_mxfp4" : "per_tensor_unquantized_tp1_estimate",
    boundary: "per_tensor_runtime_estimate",
    rank_scope: "rank_local",
    value_bytes: mxfp4 ? 800 : 320,
    candidate_bytes: mxfp4 ? 1100 : 320,
    modeled_bytes: mxfp4 ? 800 : 320,
    checkpoint_fallback_bytes: mxfp4 ? 300 : 0,
    fallback_items: mxfp4 ? [{ kind: "checkpoint_residual", name: "non-expert file residual", checkpoint_bytes: 300, reason: "mxfp4_non_expert_checkpoint_residual", detail: "file residual", value_source: "checkpoint_fallback" as const }] : [],
    checkpoint: { format: "safetensors", selection_source: "index_weight_map", files: [{ file: "model.safetensors", size_bytes: 1000 }], tensor_count: 2 },
    loading_steps: mxfp4
      ? {
          dtype_conversion: { status: "not_modeled", note: "fallback" },
          tp_sharding: { status: "not_applicable", note: "TP=1" },
          quant_transforms: { status: "not_modeled", note: "group layout" },
          model_specific_loading: { status: "modeled", note: "Marlin padding" },
          registered_buffers: { status: "not_modeled", note: "unknown" },
        }
      : steps,
    loading_adjustments: mxfp4 ? {} : { padding_delta: 10, tying_delta: -20, buffer_bytes: 30 },
    tensors: {
      layer_groups: [{ first_layer: 0, last_layer: 0, tensors: [{ name: "input_layernorm.weight", shape: [4], dtype: "bfloat16", stored_bytes: 100, runtime_dtype: "BF16", runtime_bytes: 100, status: "loaded", shard: "replicated", value_source: "runtime_modeled" as const }] }],
      other: [{ name: "embed_tokens.weight", shape: [10, 10], dtype: "BF16", stored_bytes: 200, runtime_dtype: "bfloat16", runtime_bytes: 200, status: "loaded", shard: "replicated", value_source: "runtime_modeled" as const }],
      tensor_count: 2,
      index_source: "checkpoint tensor name",
    },
    runtime_layout: mxfp4 ? {
      backend: "marlin",
      profile_id: "gpt-oss-marlin",
      expert_layout: {
        layout_algorithm: "marlin",
        num_layers: 36,
        num_experts: 128,
        hidden_size: 3,
        hidden_size_padded: 4,
        hidden_size_alignment: 4,
        intermediate_size: 4,
        intermediate_size_padded: 8,
        intermediate_size_alignment: 8,
        unpadded_expert_bytes: 700,
        padded_expert_bytes: 800,
        non_expert_bytes: 300,
        tensors_checkpoint: [{ name: "w13_weight", label: "Gate/up weights (packed FP4)", shape: [128, 3, 4], dtype: "uint8", bytes_per_element: 1, bytes: 600 }],
        tensors_runtime: [{ name: "w13_weight", label: "Gate/up weights (packed FP4)", shape: [128, 4, 8], dtype: "uint8", bytes_per_element: 1, bytes: 800 }],
      },
    } : undefined,
    unrecognized_tensor_count: 0,
    unrecognized_tensors: [],
  };
  return {
    model: {
      model_id: mxfp4 ? "openai/gpt-oss-120b" : "Qwen/Qwen2.5-7B-Instruct",
      revision: "abcdef1234567890",
      requested_revision: "main",
      architecture: "TestModel",
      model_type: "test",
      params_b: 7,
      config_dtype: "bfloat16",
      quantization: mxfp4 ? "mxfp4" : null,
      weight_path: weights.path,
      layers_by_cache_type: {}, structure: null,
      checkpoint: { format: "safetensors", shard_count: mxfp4 ? 15 : 4, total_bytes: 1000, tensor_count: mxfp4 ? 999 : 339 },
      context_limit: 32768, default_max_model_len: 32768,
      bundle: { source: "test", prepared_at: "now", manifest_sha256: "sha", alternate_quantization_metadata: { evidence: "none", files: {}, config_json_keys: {} } },
    },
    components: [{ key: "weights", label: "Model weights", value_bytes: weights.value_bytes, state: "estimated", source: weights.method, coverage: [], gaps, overlap_risk: [] }],
    explanation: { weights },
  } as unknown as EstimateResponse;
}

describe("weight estimation explanation", () => {
  it("frames the per-tensor path, scopes operands, and preserves canonical statuses", () => {
    const data = response("per-tensor");
    render(<><ModelCard model={data.model} weights={data.explanation.weights} /><WeightsCanvas data={data} previous={null} /></>);
    expect(screen.getAllByText("Per-tensor runtime estimate · unquantized · TP=1").length).toBeGreaterThan(0);
    expect(screen.getByText("This estimate uses the model configuration and safetensors headers. It does not download weight data or measure GPU memory.")).toBeTruthy();
    expect(screen.queryByText(/applies the pinned vLLM loading rules for dtype/i)).toBeNull();
    expect(screen.queryByText("Checkpoint metadata")).toBeNull();
    expect(screen.getByText("Model-level checkpoint → runtime calculation")).toBeTruthy();
    expect(screen.getByText("All runtime tensor records · model total")).toBeTruthy();
    expect(screen.getAllByText(/Runtime-modeled weight subtotal/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/320 B/).length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: /Dtype conversion · Modeled/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Tensor-parallel sharding · Not applicable/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Registered buffers · Not modeled/i })).toBeTruthy();
    expect(screen.getByText(/Checkpoint files on disk · includes file headers/)).toBeTruthy();
    expect(screen.getByText(/headers are not GPU-resident tensors/i)).toBeTruthy();
    expect(screen.getByText(/Pinned revision → model config → 4 safetensors files → 339 tensor headers/)).toBeTruthy();
  });

  it("renders backend tensor values in a semantic comparison table above the unchanged illustration", () => {
    render(<WeightsCanvas data={response("per-tensor")} previous={null} />);
    const table = screen.getByRole("table", { name: "Checkpoint and estimated runtime tensor comparison" });
    expect(within(table).getByRole("columnheader", { name: "Checkpoint" })).toBeTruthy();
    expect(within(table).getByRole("columnheader", { name: "Estimated runtime" })).toBeTruthy();
    const shapeRow = within(table).getByRole("rowheader", { name: "Shape" }).closest("tr")!;
    expect(within(shapeRow).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["[4]", "[4]"]);
    const sizeRow = within(table).getByRole("rowheader", { name: "Size" }).closest("tr")!;
    expect(within(sizeRow).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["100 B", "100 B"]);
    expect(table.querySelectorAll("[data-changed='true']")).toHaveLength(0);
    expect(screen.getByText("Runtime calculated — same size")).toBeTruthy();

    const illustration = screen.getByRole("img", { name: "input_layernorm.weight [4]" });
    expect(table.compareDocumentPosition(illustration) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("highlights only changed backend fields and explains the supported transformation", () => {
    const data = response("per-tensor");
    const tensor = data.explanation.weights.tensors!.layer_groups[0].tensors[0];
    tensor.dtype = "FP32";
    tensor.runtime_dtype = "BF16";
    tensor.stored_bytes = 164;
    tensor.runtime_bytes = 82;
    render(<WeightsCanvas data={data} previous={null} />);

    const table = screen.getByRole("table", { name: "Checkpoint and estimated runtime tensor comparison" });
    const shapeRow = within(table).getByRole("rowheader", { name: "Shape" }).closest("tr")!;
    const dtypeRow = within(table).getByRole("rowheader", { name: "Dtype" }).closest("tr")!;
    const sizeRow = within(table).getByRole("rowheader", { name: "Size" }).closest("tr")!;
    expect(within(shapeRow).getAllByRole("cell")[1].getAttribute("data-changed")).toBeNull();
    expect(within(dtypeRow).getAllByRole("cell")[1].getAttribute("data-changed")).toBe("true");
    expect(within(sizeRow).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["164 B", "82 B"]);
    expect(within(sizeRow).getAllByRole("cell")[1].getAttribute("data-changed")).toBe("true");
    expect(table.querySelectorAll("[data-changed='true']")).toHaveLength(2);
    expect(screen.getByText("Size changed")).toBeTruthy();
    expect(within(table.parentElement!).getByText("Cast from FP32 to BF16 for runtime storage.")).toBeTruthy();
  });

  it("shows the MXFP4 estimator, residual equation, representative multipliers, and all coverage items", () => {
    const data = response("mxfp4");
    render(<><ModelCard model={data.model} weights={data.explanation.weights} /><WeightsCanvas data={data} previous={null} /></>);
    expect(screen.getAllByText("MXFP4 Marlin expert-layout estimate").length).toBeGreaterThan(0);
    expect(screen.getByText("Non-expert checkpoint baseline plus padded runtime expert layout.")).toBeTruthy();
    expect(screen.getAllByText("Modeled runtime expert tensors").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Checkpoint residual fallback/).length).toBeGreaterThan(0);
    expect(screen.getByText(/× 128 experts per layer · × 36 layers/)).toBeTruthy();
    expect(screen.getByText(/One runtime-layout formula, not an individual measurement/)).toBeTruthy();
    expect(screen.queryByText(/1 of 128/)).toBeNull();
    const partial = screen.getByRole("heading", { name: "Why this estimate is partial · 4 not counted" }).parentElement!;
    expect(within(partial).getAllByRole("listitem")).toHaveLength(4);
    expect(within(partial).getByText("MoE backend selection")).toBeTruthy();
  });

  it("resets expert detail state when switching to layer tensors", async () => {
    render(<WeightsCanvas data={response("mxfp4")} previous={null} />);
    expect(screen.getAllByText(/Gate\/up weights \(packed FP4\)/).length).toBeGreaterThan(0);
    await userEvent.click(screen.getByRole("button", { name: "Layer tensors" }));
    expect(screen.getAllByText("input_layernorm.weight").length).toBeGreaterThan(0);
    const liveDetail = screen.getAllByText("input_layernorm.weight")
      .map((node) => node.closest("[aria-live='polite']"))
      .find((node): node is Element => Boolean(node))!;
    expect(liveDetail.textContent).toContain("input_layernorm.weight");
    expect(liveDetail.textContent).not.toContain("Gate/up weights");
    expect(liveDetail.textContent).not.toContain("[128, 4, 8]");
    expect(screen.getByRole("button", { name: "Layer tensors" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("Layer 1 of 1 · source index 0")).toBeTruthy();
  });

  it("exposes status definitions and keyboard-operable padding details", async () => {
    render(<WeightsCanvas data={response("mxfp4")} previous={null} />);
    fireEvent.click(screen.getByText("What the coverage statuses mean"));
    expect(screen.getByText(/the estimator calculated this step/i)).toBeTruthy();
    expect(screen.getByText(/does not apply to this model and configuration/i)).toBeTruthy();
    expect(screen.getByText(/not a confirmed complete runtime allocation/i)).toBeTruthy();
    const padding = screen.getByRole("button", { name: "Show Marlin runtime layout details" });
    padding.focus();
    await userEvent.keyboard("{Enter}");
    expect(screen.getByText("Kernel padding of this tensor")).toBeTruthy();
  });

  it("renders checkpoint fallback as one value without a runtime comparison", () => {
    const data = response("per-tensor");
    const tensor = data.explanation.weights.tensors!.layer_groups[0].tensors[0];
    tensor.value_source = "checkpoint_fallback";
    tensor.runtime_bytes = null;
    tensor.checkpoint_fallback_bytes = 100;
    tensor.reason = "Backend selection unresolved";
    data.explanation.weights.value_bytes = 220;
    data.explanation.weights.candidate_bytes = 320;
    data.explanation.weights.checkpoint_fallback_bytes = 100;
    data.explanation.weights.fallback_items = [{ kind: "module", name: "input_layernorm.weight", checkpoint_bytes: 100, reason: "backend_unresolved", detail: "Backend selection unresolved", value_source: "checkpoint_fallback" }];
    render(<WeightsCanvas data={data} previous={null} />);
    expect(screen.getAllByText("Checkpoint fallback").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Backend selection unresolved").length).toBeGreaterThan(0);
    expect(screen.queryByRole("table", { name: "Checkpoint and estimated runtime tensor comparison" })).toBeNull();
    expect(screen.queryByText(/100 B → 100 B/)).toBeNull();
  });

  it("renders mixed module groups without fabricating runtime bytes for fallback", () => {
    const data = response("per-tensor");
    data.explanation.weights.quantized_layers = {
      module_count: 2,
      groups: [
        { status: "modeled", backend: "marlin", reason: "", value_source: "runtime_modeled", module_count: 1, checkpoint_bytes: 100, runtime_bytes: 120, examples: ["layers.0.qkv_proj"] },
        { status: "not_modeled", backend: null, reason: "Backend unresolved", value_source: "checkpoint_fallback", module_count: 1, checkpoint_bytes: 80, runtime_bytes: null, examples: ["layers.1.qkv_proj"] },
      ],
      unattributed_storage: {},
    };
    data.explanation.weights.fallback_items = [{ kind: "experts", name: "MoE expert group", checkpoint_bytes: 200, reason: "expert_checkpoint_fallback", detail: "Expert layout unavailable", value_source: "checkpoint_fallback" }];
    render(<WeightsCanvas data={data} previous={null} />);
    expect(screen.getByText(/100 B → 120 B/)).toBeTruthy();
    expect(screen.getByText(/Checkpoint fallback 80 B/)).toBeTruthy();
    expect(screen.getByText("Checkpoint fallback · MoE expert group")).toBeTruthy();
    expect(screen.getByText("Expert layout unavailable")).toBeTruthy();
    expect(screen.queryByText(/80 B →/)).toBeNull();
  });

  it("shows a whole fallback reference without fabricated tensor graphics", () => {
    const data = response("per-tensor");
    data.explanation.weights.value_bytes = null;
    data.explanation.weights.candidate_bytes = 1000;
    data.explanation.weights.tensors = null;
    data.explanation.weights.fallback_items = [{ kind: "whole_model", name: "main model", checkpoint_bytes: 1000, reason: "whole_checkpoint_fallback", detail: "Detailed loading calculation unavailable", value_source: "checkpoint_fallback" }];
    render(<WeightsCanvas data={data} previous={null} />);
    expect(screen.getByText("Checkpoint fallback · main model")).toBeTruthy();
    expect(screen.getByText("Detailed loading calculation unavailable")).toBeTruthy();
    expect(screen.getByText("No tensors in this scope.")).toBeTruthy();
    expect(screen.queryByRole("table", { name: "Checkpoint and estimated runtime tensor comparison" })).toBeNull();
  });
});
