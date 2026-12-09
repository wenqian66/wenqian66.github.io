// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import type { ModelInfo } from "../../lib/fitApi";
import { TEXT_ONLY_NOTE } from "../../lib/deploymentMode";
import ModelCard from "./ModelCard";
import TextOnlyNote from "./TextOnlyNote";

afterEach(cleanup);

const EXPECTED =
  "Text-only mode: vision and audio inputs are disabled; checkpoint weights are estimated conservatively.";

function model(extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    model_id: "google/gemma-3-27b-it",
    revision: "005ad3404e59d6023443cb575daa05336842228a",
    requested_revision: "main",
    architecture: "Gemma3ForConditionalGeneration",
    model_type: "gemma3",
    params_b: 27.4,
    config_dtype: "bfloat16",
    quantization: null,
    weight_path: "unquantized_per_tensor",
    layers_by_cache_type: {},
    structure: null,
    checkpoint: { format: "safetensors", shard_count: 12, total_bytes: 54_000_000_000, tensor_count: 1247 },
    context_limit: 131072,
    default_max_model_len: 4096,
    bundle: {
      source: "fetched",
      prepared_at: "2026-12-09T00:00:00Z",
      manifest_sha256: "0".repeat(64),
      alternate_quantization_metadata: { evidence: "", files: {}, config_json_keys: {} },
    },
    ...extra,
  };
}

const TEXT_ONLY: Partial<ModelInfo> = {
  deployment_mode: "language_model_only",
  multimodal_inputs_enabled: false,
  weight_scope: "full_checkpoint_conservative",
  engine_flags: ["--language-model-only"],
};

describe("text-only deployment note", () => {
  it("uses the exact short sentence", () => {
    expect(TEXT_ONLY_NOTE).toBe(EXPECTED);
  });

  it("appears in the model summary for deployment_mode language_model_only", () => {
    render(<ModelCard model={model(TEXT_ONLY)} />);
    const note = screen.getByRole("note", { name: "Deployment mode" });
    expect(note.textContent).toBe(EXPECTED);
    // Informational styling, not the warning or error palette.
    expect(note.className).not.toMatch(/warn|bad/);
  });

  it("is absent for an ordinary text model", () => {
    render(<ModelCard model={model({ model_id: "Qwen/Qwen2.5-7B-Instruct", architecture: "Qwen2ForCausalLM" })} />);
    expect(screen.queryByText(EXPECTED)).toBeNull();
    expect(screen.queryByRole("note", { name: "Deployment mode" })).toBeNull();
  });

  it("is read only from the response field, not the name or architecture", () => {
    // A multimodal-looking model without the backend field shows nothing.
    const { container } = render(<TextOnlyNote model={model()} />);
    expect(container.textContent).toBe("");
  });
});
