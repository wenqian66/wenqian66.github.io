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
  const runtimeRecords = [
    { name: "w13_weight", label: "Gate/up weights (packed FP4)", shape: [128, 5888, 1536], dtype: "uint8", bytes_per_element: 1, bytes: 1157627904 },
    { name: "w2_weight", label: "Down weights (packed FP4)", shape: [128, 3072, 1472], dtype: "uint8", bytes_per_element: 1, bytes: 578813952 },
    { name: "w13_weight_scale", label: "Gate/up block scales (e8m0)", shape: [128, 5888, 96], dtype: "uint8", bytes_per_element: 1, bytes: 72351744 },
    { name: "w2_weight_scale", label: "Down block scales (e8m0)", shape: [128, 3072, 92], dtype: "uint8", bytes_per_element: 1, bytes: 36175872 },
    { name: "w13_bias", label: "Gate/up bias", shape: [128, 5888], dtype: "bfloat16", bytes_per_element: 2, bytes: 1507328 },
    { name: "w2_bias", label: "Down bias", shape: [128, 3072], dtype: "bfloat16", bytes_per_element: 2, bytes: 786432 },
  ];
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
    value_bytes: mxfp4 ? 66501476352 : 320,
    candidate_bytes: mxfp4 ? 70756669696 : 320,
    modeled_bytes: mxfp4 ? 66501476352 : 320,
    checkpoint_fallback_bytes: mxfp4 ? 4255193344 : 0,
    fallback_items: mxfp4 ? [{ kind: "checkpoint_residual", name: "non-expert file residual", checkpoint_bytes: 4255193344, reason: "mxfp4_non_expert_checkpoint_residual", detail: "file residual", value_source: "checkpoint_fallback" as const }] : [],
    checkpoint: { format: "safetensors", selection_source: "index_weight_map", files: [{ file: "model.safetensors", size_bytes: mxfp4 ? 65248893184 : 1000 }], tensor_count: 2 },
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
        layout_algorithm: "mxfp4_expert_round_up",
        num_layers: 36,
        num_experts: 128,
        hidden_size: 2880,
        hidden_size_padded: 3072,
        hidden_size_alignment: 256,
        intermediate_size: 2880,
        intermediate_size_padded: 2944,
        intermediate_size_alignment: 128,
        unpadded_expert_bytes: 60993699840,
        padded_expert_bytes: 66501476352,
        non_expert_bytes: 4255193344,
        tensors_runtime: runtimeRecords,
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
    expect(screen.queryByRole("group", { name: /Location inside one expert/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Layer tensors" })).toBeTruthy();
    expect(screen.getByText("Model-level checkpoint → runtime calculation")).toBeTruthy();
    expect(screen.getByText(/Calculation breakdown unavailable/)).toBeTruthy();
    expect(screen.getByText("Counted weight subtotal")).toBeTruthy();
    expect(screen.getAllByText(/320 B/).length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: /Dtype conversion · Modeled/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Tensor-parallel sharding · Not applicable/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Registered buffers · Not modeled/i })).toBeTruthy();
    expect(screen.getByText(/Checkpoint files on disk · includes file headers/)).toBeTruthy();
    expect(screen.getByText(/headers are not GPU-resident tensors/i)).toBeTruthy();
    expect(screen.getByText(/Pinned revision → model config → 4 safetensors files → 339 tensor headers/)).toBeTruthy();
  });

  it("uses complete producer operands independently of the visible catalog", () => {
    const data = response("per-tensor");
    data.explanation.weights.calculation = {
      reconciled: true, terms: [{label: "Modeled tensor storage", bytes: 320}],
      adjustments: [
        {label: "Vocabulary padding", status: "modeled", bytes: 0, note: null},
        {label: "Registered buffers", status: "not_modeled", bytes: null, note: "Buffer rule unavailable"},
      ],
    };
    const view = render(<WeightsCanvas data={data} previous={null} />);
    expect(screen.getByText("Modeled tensor storage")).toBeTruthy();
    expect(screen.getByText(/No adjustment · 0 B/)).toBeTruthy();
    expect(screen.getByText(/Registered buffers · Not modeled\./)).toBeTruthy();
    data.explanation.weights.calculation.terms[0].bytes = null;
    view.rerender(<WeightsCanvas data={data} previous={null} />);
    expect(screen.getByText(/Calculation breakdown unavailable/)).toBeTruthy();
    expect(screen.queryByText("=")).toBeNull();
  });

  it("renders backend tensor values in a semantic comparison table in the selected tensor sidebar", () => {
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
    expect(illustration).toBeTruthy();
    expect(within(screen.getByLabelText("Selected tensor details")).getByRole("table")).toBe(table);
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
    expect(screen.getByText("Modeled expert runtime")).toBeTruthy();
    expect(screen.getByText("Counted in weight estimate")).toBeTruthy();
    expect(screen.getByText("Combined reference")).toBeTruthy();
    expect(screen.getByText("Reference only · not counted")).toBeTruthy();
    expect(screen.getByText("65,248,893,184 B − 60,993,699,840 B = 4,255,193,344 B")).toBeTruthy();
    expect(screen.getByText(/128 local experts per layer · 36 applicable layers/)).toBeTruthy();
    expect(screen.queryByText(/1 of 128/)).toBeNull();
    const partial = screen.getByRole("heading", { name: "Why this estimate is partial · 4 not counted" }).parentElement!;
    expect(within(partial).getAllByRole("listitem")).toHaveLength(4);
    expect(within(partial).getByText("MoE backend selection")).toBeTruthy();
  });

  it("resets expert detail state when switching to layer tensors", async () => {
    render(<WeightsCanvas data={response("mxfp4")} previous={null} />);
    expect(screen.getAllByText(/Gate\/up weights \(packed FP4\)/).length).toBeGreaterThan(0);
    await userEvent.click(screen.getByRole("button", { name: "Checkpoint layer tensors" }));
    expect(screen.getAllByText("input_layernorm.weight").length).toBeGreaterThan(0);
    const liveDetail = screen.getAllByText("input_layernorm.weight")
      .map((node) => node.closest("[aria-live='polite']"))
      .find((node): node is Element => Boolean(node))!;
    expect(liveDetail.textContent).toContain("input_layernorm.weight");
    expect(liveDetail.textContent).not.toContain("Gate/up weights");
    expect(liveDetail.textContent).not.toContain("Estimated runtime");
    expect(screen.getByRole("button", { name: "Checkpoint layer tensors" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("Layer 1 of 1 · source index 0")).toBeTruthy();
  });

  it("shares selection between the six records, nine diagram controls and sidebar", async () => {
    render(<WeightsCanvas data={response("mxfp4")} previous={null} />);
    const button = (name: string) => screen.getByRole("button", { name });
    const diagram = screen.getByRole("group", { name: "Location inside one expert · logical structure" });
    const sidebar = screen.getByRole("complementary", { name: "Selected tensor subtotals" });
    const cases: [string, string[], string][] = [
      ["w13_weight", ["Gate W1 weight", "Up W3 weight"], "9,043,968 B"],
      ["w2_weight", ["Down W2 weight"], "4,521,984 B"],
      ["w13_weight_scale", ["Gate W1 scale", "Up W3 scale"], "565,248 B"],
      ["w2_weight_scale", ["Down W2 scale"], "282,624 B"],
      ["w13_bias", ["Gate W1 bias", "Up W3 bias"], "11,776 B"],
      ["w2_bias", ["Down W2 bias"], "6,144 B"],
    ];
    for (const [name, parts, bytes] of cases) {
      await userEvent.click(button(name));
      expect(within(diagram).getAllByRole("button", { pressed: true }).map(el => el.getAttribute("aria-label"))).toEqual(parts);
      expect(within(sidebar).getByRole("heading", { name: "Selected: " + name })).toBeTruthy();
      expect(within(sidebar).getByText(bytes)).toBeTruthy();
      for (const part of parts) {
        await userEvent.click(button(name === "w2_bias" ? "w13_weight" : "w2_bias"));
        await userEvent.click(button(part));
        expect(button(name).getAttribute("aria-pressed")).toBe("true");
      }
      expect(Boolean(screen.queryByText("Two FP4 weight values per byte."))).toBe(["w13_weight", "w2_weight"].includes(name));
    }
    button("Up W3 scale").focus();
    await userEvent.keyboard("{Enter}");
    expect(button("w13_weight_scale").getAttribute("aria-pressed")).toBe("true");
    expect(sidebar.textContent).not.toMatch(/Modeled expert runtime|checkpoint fallback|Combined reference|runtime-modeled weight subtotal|mixed weight candidate|non-expert file residual/i);
  });

  it("shows exact operands and uses only the selected record across the applicable layers", () => {
    render(<WeightsCanvas data={response("mxfp4")} previous={null} />);
    const sidebar = within(screen.getByRole("complementary", { name: "Selected tensor subtotals" }));
    expect(sidebar.getByText("5,888 × 1,536 × 1 B")).toBeTruthy();
    expect(sidebar.getByText("9,043,968 B × 128 experts")).toBeTruthy();
    expect(sidebar.getByTitle("1,157,627,904 B").textContent).toBe("1.078125 GiB");
    expect(sidebar.getByText("1.078125 GiB × 36 layers")).toBeTruthy();
    expect(sidebar.getByTitle("41,674,604,544 B").textContent).toBe("38.8125 GiB");
  });

  it("honors returned layer bytes independently and withholds unsupported multiplications", () => {
    const data = response("mxfp4");
    const w = data.explanation.weights;
    const layout = w.runtime_layout!.expert_layout!;
    const record = layout.tensors_runtime![0];
    Reflect.deleteProperty(record, "bytes_per_element");
    layout.num_layers = null;
    layout.num_experts = null;
    w.value_bytes = null;
    data.components[0].value_bytes = null;
    render(<WeightsCanvas data={data} previous={null} />);
    const sidebar = within(screen.getByRole("complementary"));
    expect(sidebar.getAllByText("Not available")).toHaveLength(2);
    expect(sidebar.getByTitle("1,157,627,904 B")).toBeTruthy();
    expect(sidebar.queryByText(/×/)).toBeNull();
    expect(screen.queryByText("Counted in weight estimate")).toBeNull();
  });

  it("preserves an independent fallback with the same byte value and reports a reduced contribution", () => {
    const data = response("mxfp4");
    const w = data.explanation.weights;
    w.fallback_items!.push({ ...w.fallback_items![0], kind: "drafter", name: "draft model" });
    w.value_bytes = 42;
    data.components[0].value_bytes = 42;
    render(<WeightsCanvas data={data} previous={null} />);
    expect(screen.queryByText("Counted in weight estimate")).toBeNull();
    expect(screen.getByText("Counted weight subtotal: 42 B")).toBeTruthy();
    expect(screen.getByText("Additional checkpoint fallback · draft model · 4,255,193,344 B")).toBeTruthy();
    expect(screen.queryByText(/non-expert file residual/i)).toBeNull();
  });

  it("derives a missing layer subtotal for matching local scope and preserves zero", () => {
    const data = response("mxfp4");
    const layout = data.explanation.weights.runtime_layout!.expert_layout!;
    const record = layout.tensors_runtime![0];
    Reflect.deleteProperty(record, "bytes");
    const view = render(<WeightsCanvas data={data} previous={null} />);
    const sidebar = within(screen.getByRole("complementary"));
    expect(sidebar.getByTitle("41,674,604,544 B")).toBeTruthy();
    layout.num_experts = null;
    view.rerender(<WeightsCanvas data={data} previous={null} />);
    expect(sidebar.getAllByText("Not available")).toHaveLength(2);
    layout.num_experts = 128;
    record.shape = [128, 0, 100];
    view.rerender(<WeightsCanvas data={data} previous={null} />);
    expect(sidebar.getAllByText("0 B")).toHaveLength(3);
    expect(sidebar.getByText("0 B × 128 experts")).toBeTruthy();
  });

  it("keeps unknown records inspectable and disables unavailable diagram controls", () => {
    const data = response("mxfp4");
    const layout = data.explanation.weights.runtime_layout!.expert_layout!;
    layout.tensors_runtime = [{ ...layout.tensors_runtime![0], name: "future_layout" }];
    render(<WeightsCanvas data={data} previous={null} />);
    const diagram = within(screen.getByRole("group", { name: "Location inside one expert · logical structure" }));
    expect(diagram.queryByRole("button", { pressed: true })).toBeNull();
    expect(diagram.getAllByRole("button").every(el => el.hasAttribute("disabled"))).toBe(true);
    expect(screen.getByRole("heading", { name: "Selected: future_layout" })).toBeTruthy();
  });

  it("browses both checkpoint catalogs using only stored metadata", async () => {
    const data = response("mxfp4");
    const catalog = data.explanation.weights.tensors!;
    for (const record of [...catalog.layer_groups[0].tensors, ...catalog.other]) {
      record.status = "stored_only";
      delete record.runtime_dtype;
      delete record.runtime_bytes;
    }
    render(<WeightsCanvas data={data} previous={null} />);
    for (const tab of ["Checkpoint layer tensors", "Checkpoint other tensors (1)"]) {
      await userEvent.click(screen.getByRole("button", { name: tab }));
      expect(screen.getByText("Checkpoint metadata only. Runtime weights are estimated through the expert-layout path.")).toBeTruthy();
      expect(screen.queryByRole("table")).toBeNull();
      expect(screen.queryByText("Estimated runtime")).toBeNull();
      expect(screen.queryByText(/non-expert file residual/i)).toBeNull();
      expect(screen.getByText("2 checkpoint tensors")).toBeTruthy();
    }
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
