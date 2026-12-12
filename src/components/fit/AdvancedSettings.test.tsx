// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { SettingOptions } from "../../lib/fitApi";
import AdvancedSettings from "./AdvancedSettings";

afterEach(cleanup);

const options: SettingOptions = {
  runtime_dtype: { automatic_value: "bfloat16", automatic_reason: "profile", choices: ["bfloat16"], unavailable: [] },
  kv_cache_dtype: { automatic_rule: "profile", choices_by_runtime_dtype: { bfloat16: ["bfloat16"] }, unavailable: [] },
  max_num_batched_tokens: { min: 1, max: 65536, source: "profile" },
  affects: {},
};

describe("vLLM backend environment controls", () => {
  it("shows the unset defaults, blocks batch-invariant enablement on A100, and reports edits", () => {
    const onChange = vi.fn();
    render(
      <AdvancedSettings
        open
        onToggle={() => undefined}
        values={{
          runtime_dtype: "",
          kv_cache_dtype: "",
          max_num_batched_tokens: "",
          vllm_batch_invariant: "default",
          vllm_marlin_input_dtype: "default",
          vllm_disabled_kernels: "",
        }}
        onChange={onChange}
        options={options}
        resolved={null}
        errors={{}}
        revisionSlot={null}
        revisionLabel="main"
      />,
    );

    expect(screen.getByText("These settings describe the vLLM environment to estimate. Defaults leave the variables unset.")).toBeTruthy();
    const batch = screen.getByLabelText("Batch-invariant mode") as HTMLSelectElement;
    const enabled = Array.from(batch.options).find((option) => option.value === "enabled");
    expect(enabled?.disabled).toBe(true);
    fireEvent.change(batch, { target: { value: "disabled" } });
    fireEvent.change(screen.getByLabelText("Marlin input dtype"), { target: { value: "fp8" } });
    fireEvent.change(screen.getByLabelText("Disabled kernels"), { target: { value: "MarlinLinearKernel" } });
    expect(onChange).toHaveBeenCalledWith("vllm_batch_invariant", "disabled");
    expect(onChange).toHaveBeenCalledWith("vllm_marlin_input_dtype", "fp8");
    expect(onChange).toHaveBeenCalledWith("vllm_disabled_kernels", "MarlinLinearKernel");
  });
});
