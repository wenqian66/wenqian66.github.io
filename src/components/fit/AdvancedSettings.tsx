import type { ReactNode } from "react";
import type { ResolvedInput, SettingOptions } from "../../lib/fitApi";
import { formatInt } from "../../lib/format";
import { COMPONENT_SHORT, ORIGIN_LABELS } from "../../lib/presentation";

export interface AdvancedValues {
  runtime_dtype: string;
  kv_cache_dtype: string;
  max_num_batched_tokens: string;
  vllm_batch_invariant: "default" | "enabled" | "disabled";
  vllm_marlin_input_dtype: "default" | "int8" | "fp8";
  vllm_disabled_kernels: string;
}

type AdvancedKey = keyof AdvancedValues;

function Affects({ entry }: { entry?: { components: string[]; note: string } }) {
  if (!entry || entry.components.length === 0) return null;
  return (
    <p className="mt-1 text-xs text-muted">
      Can change: {entry.components.map((key) => COMPONENT_SHORT[key] ?? key).join(", ")}
      {entry.note && <span className="block">{entry.note}</span>}
    </p>
  );
}

function Origin({ row, overridden }: { row: ResolvedInput | undefined; overridden: boolean }) {
  // The resolved row describes the last estimate; while the field differs from
  // what was submitted, it no longer describes the current form value.
  if (overridden) return <span className="text-xs text-muted">Source: you</span>;
  if (!row) return <span className="text-xs text-muted">Source: resolved when you estimate</span>;
  return (
    <span className="text-xs text-muted">
      Last estimate: <span className="font-mono text-ink">{row.value === null ? "not resolved" : String(row.value)}</span>{" "}
      · {row.origin ? ORIGIN_LABELS[row.origin] : "source not reported"}
    </span>
  );
}

function SettingRow({
  title,
  description,
  htmlFor,
  children,
  footer,
  onReset,
  showReset,
}: {
  title: string;
  description: string;
  htmlFor: string;
  children: ReactNode;
  footer: ReactNode;
  onReset?: () => void;
  showReset: boolean;
}) {
  return (
    <div className="border-t border-line pt-3 first:border-t-0 first:pt-0">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={htmlFor} className="text-sm font-medium">
          {title}
        </label>
        {showReset && onReset && (
          <button type="button" onClick={onReset} className="min-h-8 text-xs text-accent underline underline-offset-2">
            Use automatic
          </button>
        )}
      </div>
      <p className="mt-0.5 text-xs text-muted">{description}</p>
      <div className="mt-1.5">{children}</div>
      <div className="mt-1">{footer}</div>
    </div>
  );
}

/**
 * Optional settings the service accepts for the loaded model. Choices come
 * from the service's probed options; nothing here decides what is valid.
 */
export default function AdvancedSettings({
  open,
  onToggle,
  values,
  onChange,
  options,
  resolved,
  errors,
  revisionSlot,
  revisionLabel,
}: {
  open: boolean;
  onToggle: (open: boolean) => void;
  values: AdvancedValues;
  onChange: (key: AdvancedKey, value: string) => void;
  options: SettingOptions | null;
  /** Resolved inputs from the last estimate, only when it matches the loaded model. */
  resolved: ResolvedInput[] | null;
  errors: Partial<Record<AdvancedKey, string>>;
  revisionSlot: ReactNode;
  revisionLabel: string;
}) {
  const row = (key: string) => resolved?.find((item) => item.key === key);
  const overrides = (Object.keys(values) as AdvancedKey[]).filter((key) => {
    if (key === "vllm_batch_invariant" || key === "vllm_marlin_input_dtype") return values[key] !== "default";
    return values[key].trim() !== "";
  }).length;
  const effectiveRuntime = values.runtime_dtype || options?.runtime_dtype.automatic_value || "";
  const kvChoices = options?.kv_cache_dtype.choices_by_runtime_dtype[effectiveRuntime] ?? [];
  const summaryParts = [
    `revision ${revisionLabel}`,
    `dtype ${values.runtime_dtype || (row("runtime_dtype")?.value as string | undefined) || options?.runtime_dtype.automatic_value || "auto"}`,
    `KV ${values.kv_cache_dtype || (row("kv_cache_storage_dtype")?.value as string | undefined) || "auto"}`,
  ];
  const batched = values.max_num_batched_tokens || row("max_num_batched_tokens")?.value;
  if (batched) summaryParts.push(`batch ${formatInt(Number(batched))} tokens`);
  const hasError = Object.values(errors).some(Boolean);

  return (
    <div className="rounded border border-line">
      <button
        type="button"
        aria-expanded={open || hasError}
        aria-controls="advanced-settings"
        onClick={() => onToggle(!open)}
        className="flex min-h-11 w-full items-center justify-between gap-2 px-3 py-2 text-left"
      >
        <span className="min-w-0">
          <span className="block text-sm font-medium">
            Advanced settings
            {overrides > 0 && (
              <span className="ml-2 rounded bg-accent-soft px-1.5 py-0.5 text-xs font-normal text-accent">
                {overrides} override{overrides > 1 ? "s" : ""}
              </span>
            )}
          </span>
          <span className="block truncate text-xs text-muted">{summaryParts.join(" · ")}</span>
        </span>
        <span aria-hidden="true" className={`text-muted transition-transform ${open || hasError ? "rotate-90" : ""}`}>
          ▸
        </span>
      </button>
      {/* Kept mounted while collapsed so hidden edits still mark a result stale. */}
      <div id="advanced-settings" hidden={!(open || hasError)} className="space-y-3 border-t border-line px-3 py-3">
        {revisionSlot}
        {!options ? (
          <p className="text-xs text-muted">Load a model to see the settings it accepts.</p>
        ) : (
          <>
            <p className="text-xs text-muted">
              These settings describe the vLLM environment to estimate. Defaults leave the variables unset.
            </p>
            <SettingRow
              title="Runtime dtype"
              description="The number format the engine computes in. Unquantized weights are cast to it."
              htmlFor="runtime_dtype"
              showReset={values.runtime_dtype !== ""}
              onReset={() => onChange("runtime_dtype", "")}
              footer={
                <>
                  <Origin row={row("runtime_dtype")} overridden={values.runtime_dtype !== ""} />
                  <Affects entry={options.affects.runtime_dtype} />
                  {options.runtime_dtype.unavailable.length > 0 && (
                    <p className="mt-1 text-xs text-muted">
                      Not offered:{" "}
                      {options.runtime_dtype.unavailable.map((item) => `${item.value} (${item.reason})`).join("; ")}.
                    </p>
                  )}
                </>
              }
            >
              <select
                id="runtime_dtype"
                value={values.runtime_dtype}
                onChange={(event) => onChange("runtime_dtype", event.target.value)}
                aria-invalid={Boolean(errors.runtime_dtype)}
                className="min-h-10 w-full rounded border border-line bg-panel px-2 text-sm"
              >
                <option value="">Automatic ({options.runtime_dtype.automatic_value})</option>
                {options.runtime_dtype.choices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
              <p className="mt-1 text-xs text-muted">Automatic rule: {options.runtime_dtype.automatic_reason}</p>
              {errors.runtime_dtype && <p className="mt-1 text-xs text-bad">{errors.runtime_dtype}</p>}
            </SettingRow>

            <SettingRow
              title="KV cache dtype"
              description="How cached keys and values are stored. A narrower format stores more tokens in the same memory."
              htmlFor="kv_cache_dtype"
              showReset={values.kv_cache_dtype !== ""}
              onReset={() => onChange("kv_cache_dtype", "")}
              footer={
                <>
                  <Origin row={row("kv_cache_storage_dtype")} overridden={values.kv_cache_dtype !== ""} />
                  <Affects entry={options.affects.kv_cache_dtype} />
                  {options.kv_cache_dtype.unavailable.length > 0 && (
                    <details className="mt-1 text-xs text-muted">
                      <summary className="cursor-pointer">
                        {options.kv_cache_dtype.unavailable.length} engine KV formats the calculator cannot estimate here
                        (reason for each below)
                      </summary>
                      <ul className="mt-1 space-y-0.5">
                        {options.kv_cache_dtype.unavailable.map((item) => (
                          <li key={item.value}>
                            <span className="font-mono">{item.value}</span>: {item.reason}
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                </>
              }
            >
              <select
                id="kv_cache_dtype"
                value={values.kv_cache_dtype}
                onChange={(event) => onChange("kv_cache_dtype", event.target.value)}
                aria-invalid={Boolean(errors.kv_cache_dtype)}
                className="min-h-10 w-full rounded border border-line bg-panel px-2 text-sm"
              >
                <option value="">Automatic</option>
                {kvChoices.map((choice) => (
                  <option key={choice} value={choice}>
                    {choice}
                  </option>
                ))}
              </select>
              {options.kv_cache_dtype.automatic_rule && (
                <p className="mt-1 text-xs text-muted">Automatic rule: {options.kv_cache_dtype.automatic_rule}</p>
              )}
              {errors.kv_cache_dtype && <p className="mt-1 text-xs text-bad">{errors.kv_cache_dtype}</p>}
            </SettingRow>

            <SettingRow
              title="Max batched tokens per step"
              description="The most tokens the scheduler processes in one forward pass. Activation tensors are sized by it."
              htmlFor="max_num_batched_tokens"
              showReset={values.max_num_batched_tokens !== ""}
              onReset={() => onChange("max_num_batched_tokens", "")}
              footer={
                <>
                  <Origin row={row("max_num_batched_tokens")} overridden={values.max_num_batched_tokens !== ""} />
                  <Affects entry={options.affects.max_num_batched_tokens} />
                  <p className="mt-1 text-xs text-muted">
                    {formatInt(options.max_num_batched_tokens.min)}–{formatInt(options.max_num_batched_tokens.max)}{" "}
                    ({options.max_num_batched_tokens.source}). vLLM may reject values that its own startup checks do
                    not allow; those checks are not modeled here.
                  </p>
                </>
              }
            >
              <input
                id="max_num_batched_tokens"
                type="text"
                inputMode="numeric"
                autoComplete="off"
                placeholder="Automatic"
                value={values.max_num_batched_tokens}
                onChange={(event) => onChange("max_num_batched_tokens", event.target.value)}
                aria-invalid={Boolean(errors.max_num_batched_tokens)}
                className={`min-h-10 w-full rounded border bg-panel px-3 text-sm tabular-nums ${
                  errors.max_num_batched_tokens ? "border-bad" : "border-line"
                }`}
              />
              {errors.max_num_batched_tokens && (
                <p className="mt-1 text-xs text-bad">{errors.max_num_batched_tokens}</p>
              )}
            </SettingRow>

            <SettingRow
              title="Batch-invariant mode"
              description="Controls VLLM_BATCH_INVARIANT for the estimated configuration."
              htmlFor="vllm_batch_invariant"
              showReset={false}
              footer={
                errors.vllm_batch_invariant ? (
                  <p className="text-xs text-bad">{errors.vllm_batch_invariant}</p>
                ) : (
                  <p className="text-xs text-muted">Enabled requires NVIDIA compute capability 9.0 or newer.</p>
                )
              }
            >
              <select
                id="vllm_batch_invariant"
                value={values.vllm_batch_invariant}
                onChange={(event) => onChange("vllm_batch_invariant", event.target.value)}
                aria-invalid={Boolean(errors.vllm_batch_invariant)}
                className="min-h-10 w-full rounded border border-line bg-panel px-2 text-sm"
              >
                <option value="default">Default (unset)</option>
                <option value="enabled" disabled>Enabled (unavailable on A100)</option>
                <option value="disabled">Disabled</option>
              </select>
            </SettingRow>

            <SettingRow
              title="Marlin input dtype"
              description="Controls VLLM_MARLIN_INPUT_DTYPE for compatible quantized modules."
              htmlFor="vllm_marlin_input_dtype"
              showReset={false}
              footer={
                errors.vllm_marlin_input_dtype && (
                  <p className="text-xs text-bad">{errors.vllm_marlin_input_dtype}</p>
                )
              }
            >
              <select
                id="vllm_marlin_input_dtype"
                value={values.vllm_marlin_input_dtype}
                onChange={(event) => onChange("vllm_marlin_input_dtype", event.target.value)}
                aria-invalid={Boolean(errors.vllm_marlin_input_dtype)}
                className="min-h-10 w-full rounded border border-line bg-panel px-2 text-sm"
              >
                <option value="default">Default (unset)</option>
                <option value="int8">int8</option>
                <option value="fp8">fp8</option>
              </select>
            </SettingRow>

            <SettingRow
              title="Disabled kernels"
              description="Comma-separated vLLM kernel class names to place in VLLM_DISABLED_KERNELS."
              htmlFor="vllm_disabled_kernels"
              showReset={values.vllm_disabled_kernels !== ""}
              onReset={() => onChange("vllm_disabled_kernels", "")}
              footer={
                errors.vllm_disabled_kernels ? (
                  <p className="text-xs text-bad">{errors.vllm_disabled_kernels}</p>
                ) : (
                  <p className="text-xs text-muted">Leave empty for Default (unset).</p>
                )
              }
            >
              <input
                id="vllm_disabled_kernels"
                type="text"
                autoComplete="off"
                spellCheck={false}
                placeholder="Default (unset)"
                value={values.vllm_disabled_kernels}
                onChange={(event) => onChange("vllm_disabled_kernels", event.target.value)}
                aria-invalid={Boolean(errors.vllm_disabled_kernels)}
                className={`min-h-10 w-full rounded border bg-panel px-3 text-sm ${
                  errors.vllm_disabled_kernels ? "border-bad" : "border-line"
                }`}
              />
            </SettingRow>

            <div className="border-t border-line pt-3 text-xs text-muted">
              Hardware, engine version and parallelism are fixed by this calculator's single profile.
            </div>
          </>
        )}
      </div>
    </div>
  );
}
