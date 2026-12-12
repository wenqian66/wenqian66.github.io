import { describe, expect, it } from "vitest";
import { isSubmittedFormStale, type FormValues } from "./FitCalculator";

const submitted: FormValues = {
  model_id: "Qwen/Qwen2.5-7B-Instruct",
  revision: "main",
  available_vram_gib: "70",
  max_model_len: "4096",
  max_num_seqs: "4",
  runtime_dtype: "",
  kv_cache_dtype: "",
  max_num_batched_tokens: "",
  vllm_batch_invariant: "default",
  vllm_marlin_input_dtype: "default",
  vllm_disabled_kernels: "",
};

describe("fit calculator stale results", () => {
  it.each([
    ["vllm_batch_invariant", "disabled"],
    ["vllm_marlin_input_dtype", "int8"],
    ["vllm_disabled_kernels", "MarlinLinearKernel"],
  ] as const)("marks a result stale when %s changes", (key, value) => {
    expect(isSubmittedFormStale({ ...submitted, [key]: value }, submitted)).toBe(true);
  });
});
