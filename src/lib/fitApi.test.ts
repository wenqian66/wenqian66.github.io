import { describe, expect, it } from "vitest";
import { backendEnvironmentRequestFields } from "./fitApi";

describe("backend environment request fields", () => {
  it("sends the selected unset scenario without a raw sentinel", () => {
    expect(
      backendEnvironmentRequestFields({
        vllm_batch_invariant: "default",
        vllm_marlin_input_dtype: "default",
        vllm_disabled_kernels: "",
      }),
    ).toEqual({
      vllm_batch_invariant: "default",
      vllm_marlin_input_dtype: "default",
    });
  });

  it("sends explicit selections and a normalized comma-separated kernel list", () => {
    expect(
      backendEnvironmentRequestFields({
        vllm_batch_invariant: "disabled",
        vllm_marlin_input_dtype: "int8",
        vllm_disabled_kernels: "MarlinLinearKernel, CutlassLinearKernel",
      }),
    ).toEqual({
      vllm_batch_invariant: "disabled",
      vllm_marlin_input_dtype: "int8",
      vllm_disabled_kernels: "MarlinLinearKernel,CutlassLinearKernel",
    });
  });
});
