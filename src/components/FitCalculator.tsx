import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  ApiError,
  checkedToken,
  backendEnvironmentRequestFields,
  fetchProfile,
  postEstimate,
  resolveModel,
  TOKEN_HEADER,
  type EstimateRequest,
  type EstimateResponse,
  type ModelInfo,
  type Profile,
} from "../lib/fitApi";
import { formatBytes, formatInt } from "../lib/format";
import { compareResponses, INPUT_LABELS, type Comparison, type ComponentKey, type InputKey } from "../lib/presentation";
import AdvancedSettings from "./fit/AdvancedSettings";
import GuardDetails from "./fit/GuardDetails";
import HubTokenField, { AccessError, isAccessError } from "./fit/HubTokenField";
import ModelCard from "./fit/ModelCard";
import { Playground, ResultSummary } from "./fit/ResultPanel";

const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const REVISION = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$/;

export interface FormValues {
  model_id: string;
  revision: string;
  available_vram_gib: string;
  max_model_len: string;
  max_num_seqs: string;
  /** Optional overrides; "" keeps the automatic resolution. */
  runtime_dtype: string;
  kv_cache_dtype: string;
  max_num_batched_tokens: string;
  vllm_batch_invariant: "default" | "enabled" | "disabled";
  vllm_marlin_input_dtype: "default" | "int8" | "fp8";
  vllm_disabled_kernels: string;
}

type FieldErrors = Partial<Record<keyof FormValues, string>>;

type ModelState =
  | { kind: "none" }
  | { kind: "loading"; modelId: string; revision: string }
  | { kind: "error"; error: ApiError; modelId: string; revision: string }
  | { kind: "loaded"; info: ModelInfo; modelId: string; revision: string };

type RunState = { kind: "idle" } | { kind: "loading" } | { kind: "error"; error: ApiError };

/** The last successful estimate. It stays on screen, marked stale, until a new one succeeds. */
interface ResultState {
  data: EstimateResponse;
  submitted: FormValues;
  comparison: Comparison | null;
}

function cleanRevision(raw: string): string {
  return raw.trim() || "main";
}

function validateModel(values: FormValues): FieldErrors {
  const errors: FieldErrors = {};
  if (!MODEL_ID.test(values.model_id.trim())) {
    errors.model_id = "Enter a Hugging Face model id such as owner/model-name.";
  }
  const revision = cleanRevision(values.revision);
  if (!REVISION.test(revision) || revision.includes("..")) {
    errors.revision = "Enter a branch, tag or commit SHA.";
  }
  return errors;
}

function validateRun(values: FormValues, profile: Profile, model: ModelInfo): FieldErrors {
  const errors: FieldErrors = {};
  const vramMax = profile.limits.available_vram_gib.max;
  const vram = Number(values.available_vram_gib);
  if (values.available_vram_gib.trim() === "") {
    errors.available_vram_gib = "Enter the VRAM you can allocate.";
  } else if (!Number.isFinite(vram) || vram <= 0 || vram > vramMax) {
    errors.available_vram_gib = `Enter a number above 0 and at most ${vramMax}.`;
  }
  const integer = (raw: string, min: number, max: number) => {
    const value = Number(raw);
    if (raw.trim() === "" || !Number.isInteger(value) || value < min || value > max) {
      return `Enter a whole number from ${formatInt(min)} to ${formatInt(max)}.`;
    }
    return undefined;
  };
  const ctx = integer(values.max_model_len, profile.limits.max_model_len.min, model.context_limit);
  if (ctx) errors.max_model_len = ctx;
  const seqs = integer(values.max_num_seqs, profile.limits.max_num_seqs.min, profile.limits.max_num_seqs.max);
  if (seqs) errors.max_num_seqs = seqs;
  const options = model.settings;
  if (values.max_num_batched_tokens.trim() !== "" && options) {
    const batched = integer(
      values.max_num_batched_tokens,
      options.max_num_batched_tokens.min,
      options.max_num_batched_tokens.max,
    );
    if (batched) errors.max_num_batched_tokens = batched;
  }
  if (values.runtime_dtype && options && !options.runtime_dtype.choices.includes(values.runtime_dtype)) {
    errors.runtime_dtype = "This dtype is not available for the loaded model.";
  }
  if (values.kv_cache_dtype && options) {
    const runtime = values.runtime_dtype || options.runtime_dtype.automatic_value;
    if (!(options.kv_cache_dtype.choices_by_runtime_dtype[runtime] ?? []).includes(values.kv_cache_dtype)) {
      errors.kv_cache_dtype = `Not available with runtime dtype ${runtime} for this model.`;
    }
  }
  if (values.vllm_batch_invariant === "enabled") {
    errors.vllm_batch_invariant = "Batch-invariant mode requires compute capability 9.0 or newer and is unavailable on this A100 profile.";
  }
  if (values.vllm_disabled_kernels.trim()) {
    const kernel = /^[A-Za-z_][A-Za-z0-9_.]*$/;
    const entries = values.vllm_disabled_kernels.split(",").map((item) => item.trim());
    if (entries.some((item) => !kernel.test(item))) {
      errors.vllm_disabled_kernels = "Enter comma-separated kernel class names.";
    }
  }
  return errors;
}

export function isSubmittedFormStale(current: FormValues, submitted: FormValues): boolean {
  return (Object.keys(current) as (keyof FormValues)[]).some((key) => current[key] !== submitted[key]);
}

function Field({
  id,
  label,
  unit,
  hint,
  value,
  error,
  onChange,
  inputMode,
  required,
  placeholder,
  disabled,
  compact,
}: {
  id: keyof FormValues;
  label: string;
  unit?: string;
  hint?: string;
  value: string;
  error?: string;
  onChange: (value: string) => void;
  inputMode: "decimal" | "numeric" | "text";
  required?: boolean;
  placeholder?: string;
  disabled?: boolean;
  /** Compact top-bar field: the hint stays available to screen readers only. */
  compact?: boolean;
}) {
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  return (
    <div>
      <label htmlFor={id} className="block text-sm font-medium">
        {label}
        {required && <span className="ml-1 text-xs font-normal text-muted">required</span>}
      </label>
      <div className="mt-1 flex items-center gap-2">
        <input
          id={id}
          name={id}
          type="text"
          inputMode={inputMode}
          autoComplete="off"
          autoCapitalize="off"
          spellCheck={false}
          value={value}
          placeholder={placeholder}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value)}
          aria-invalid={Boolean(error)}
          aria-describedby={`${hint ? hintId : ""}${error ? ` ${errorId}` : ""}` || undefined}
          className={`w-full rounded border bg-panel px-3 py-2 text-sm tabular-nums outline-none focus:border-accent disabled:opacity-60 ${
            error ? "border-bad" : "border-line"
          }`}
        />
        {unit && <span className="text-sm text-muted">{unit}</span>}
      </div>
      {hint && (
        <p id={hintId} className={compact ? "sr-only" : "mt-1 text-xs text-muted"}>
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} className="mt-1 text-xs text-bad">
          {error}
        </p>
      )}
    </div>
  );
}

export default function FitCalculator() {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [profileError, setProfileError] = useState<ApiError | null>(null);
  const [values, setValues] = useState<FormValues>({
    model_id: "",
    revision: "",
    available_vram_gib: "",
    max_model_len: "",
    max_num_seqs: "",
    runtime_dtype: "",
    kv_cache_dtype: "",
    max_num_batched_tokens: "",
    vllm_batch_invariant: "default",
    vllm_marlin_input_dtype: "default",
    vllm_disabled_kernels: "",
  });
  const [contextTouched, setContextTouched] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [model, setModel] = useState<ModelState>({ kind: "none" });
  const [run, setRun] = useState<RunState>({ kind: "idle" });
  const [result, setResult] = useState<ResultState | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [selectedComponent, setSelectedComponent] = useState<ComponentKey>("weights");
  const [coverageOpen, setCoverageOpen] = useState(false);
  const coverageId = useId();
  // Optional Hugging Face token: page memory only (never stored, never in
  // FormValues, results, the URL or anything exported).
  const [hfToken, setHfToken] = useState("");
  const [tokenOpen, setTokenOpen] = useState(false);
  const [tokenError, setTokenError] = useState<string | undefined>(undefined);
  const tokenInputRef = useRef<HTMLInputElement | null>(null);
  // Request sequence numbers: a response is applied only if no newer model
  // load (or estimate) was started, so an older in-flight answer can never
  // overwrite the result of a newer model/token submission.
  const loadSeq = useRef(0);
  const runSeq = useRef(0);

  const loadProfile = useCallback(() => {
    setProfileError(null);
    fetchProfile()
      .then((data) => {
        setProfile(data);
        setValues((current) => ({
          ...current,
          max_model_len: current.max_model_len || String(data.defaults.max_model_len),
          max_num_seqs: current.max_num_seqs || String(data.defaults.max_num_seqs),
        }));
      })
      .catch((error: ApiError) => setProfileError(error));
  }, []);

  useEffect(loadProfile, [loadProfile]);

  const update = (key: keyof FormValues) => (value: string) => {
    setValues((current) => ({ ...current, [key]: value }));
    setFieldErrors((current) => ({ ...current, [key]: undefined }));
    if (key === "max_model_len") setContextTouched(true);
  };
  const [kvResetNote, setKvResetNote] = useState<string | null>(null);

  /** The token to send ("" = anonymous), or null after showing why it is invalid. */
  const tokenForRequest = (): string | null => {
    try {
      const token = checkedToken(hfToken);
      setTokenError(undefined);
      return token;
    } catch (error) {
      setTokenError((error as Error).message);
      setTokenOpen(true);
      return null;
    }
  };

  const changeToken = (value: string) => {
    setHfToken(value);
    setTokenError(undefined);
  };

  /** Clear forgets the token and abandons requests that carried it. */
  const clearToken = () => {
    setHfToken("");
    setTokenError(undefined);
    loadSeq.current += 1;
    runSeq.current += 1;
    setModel((current) => (current.kind === "loading" ? { kind: "none" } : current));
    setRun((current) => (current.kind === "loading" ? { kind: "idle" } : current));
  };

  const editToken = () => {
    setTokenOpen(true);
    requestAnimationFrame(() => tokenInputRef.current?.focus());
  };

  const loadModel = async (modelId: string, revisionInput: string) => {
    const trimmed = modelId.trim();
    const revision = cleanRevision(revisionInput);
    const errors = validateModel({ ...values, model_id: trimmed, revision });
    setFieldErrors((current) => ({ ...current, model_id: errors.model_id, revision: errors.revision }));
    if (errors.model_id || errors.revision) return;
    const token = tokenForRequest();
    if (token === null) return;
    const seq = ++loadSeq.current;
    // An estimate still running for the previous model must not land after this load.
    runSeq.current += 1;
    setRun((current) => (current.kind === "loading" ? { kind: "idle" } : current));
    setModel({ kind: "loading", modelId: trimmed, revision });
    try {
      const info = await resolveModel(trimmed, revision, token);
      if (seq !== loadSeq.current) return; // superseded by a newer load or Clear
      setModel({ kind: "loaded", info, modelId: trimmed, revision });
      {
        const options = info.settings;
        const dropped: string[] = [];
        const runtimeOk = !values.runtime_dtype || (options?.runtime_dtype.choices.includes(values.runtime_dtype) ?? false);
        if (!runtimeOk) dropped.push(`runtime dtype ${values.runtime_dtype}`);
        const effective = (runtimeOk && values.runtime_dtype) || options?.runtime_dtype.automatic_value || "";
        if (
          values.kv_cache_dtype &&
          !(options?.kv_cache_dtype.choices_by_runtime_dtype[effective] ?? []).includes(values.kv_cache_dtype)
        ) {
          dropped.push(`KV cache dtype ${values.kv_cache_dtype}`);
        }
        setKvResetNote(
          dropped.length > 0 ? `This model does not accept ${dropped.join(" or ")}; set back to automatic.` : null,
        );
      }
      setValues((current) => {
        // Overrides chosen for another model are kept only if this model accepts them.
        const options = info.settings;
        const runtime =
          options && options.runtime_dtype.choices.includes(current.runtime_dtype) ? current.runtime_dtype : "";
        const effective = runtime || options?.runtime_dtype.automatic_value || "";
        const kv =
          options && (options.kv_cache_dtype.choices_by_runtime_dtype[effective] ?? []).includes(current.kv_cache_dtype)
            ? current.kv_cache_dtype
            : "";
        return {
          ...current,
          runtime_dtype: runtime,
          kv_cache_dtype: kv,
          max_model_len:
            !contextTouched || Number(current.max_model_len) > info.context_limit
              ? String(info.default_max_model_len)
              : current.max_model_len,
        };
      });
    } catch (error) {
      if (seq !== loadSeq.current) return;
      const apiError = error as ApiError;
      const tokenField = apiError.fields?.find((item) => item.field === TOKEN_HEADER);
      if (tokenField) {
        setTokenError(tokenField.message);
        setTokenOpen(true);
      }
      setModel({ kind: "error", error: apiError, modelId: trimmed, revision });
    }
  };

  const pickExample = (example: Profile["examples"][number]) => {
    setValues((current) => ({ ...current, model_id: example.model_id, revision: example.revision }));
    setFieldErrors((current) => ({ ...current, model_id: undefined, revision: undefined }));
    void loadModel(example.model_id, example.revision);
  };

  // The loaded model only counts while the inputs still name it.
  const loadedModel =
    model.kind === "loaded" &&
    model.modelId === values.model_id.trim() &&
    model.revision === cleanRevision(values.revision)
      ? model.info
      : null;
  const modelInputsChanged = model.kind === "loaded" && !loadedModel;

  const stale = useMemo(
    () =>
      result !== null &&
      (isSubmittedFormStale(values, result.submitted) || !loadedModel),
    [result, values, loadedModel],
  );

  // Request fields edited since the last estimate (same model only).
  const pendingInputs: InputKey[] = result
    ? (Object.keys(INPUT_LABELS) as InputKey[]).filter((key) => values[key] !== result.submitted[key])
    : [];

  const submit = async (event?: { preventDefault(): void }) => {
    event?.preventDefault();
    if (!profile) return;
    if (!loadedModel) {
      if (model.kind !== "loading") await loadModel(values.model_id, values.revision);
      return;
    }
    const errors = validateRun(values, profile, loadedModel);
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) return;
    const submitted = { ...values };
    const request: EstimateRequest = {
      model_id: loadedModel.model_id,
      revision: loadedModel.revision,
      hardware_profile_id: profile.hardware.id,
      engine_profile_id: profile.engine.id,
      available_vram_gib: Number(submitted.available_vram_gib),
      max_model_len: Number(submitted.max_model_len),
      max_num_seqs: Number(submitted.max_num_seqs),
      ...(submitted.runtime_dtype ? { runtime_dtype: submitted.runtime_dtype } : {}),
      ...(submitted.kv_cache_dtype ? { kv_cache_dtype: submitted.kv_cache_dtype } : {}),
      ...(submitted.max_num_batched_tokens.trim()
        ? { max_num_batched_tokens: Number(submitted.max_num_batched_tokens) }
        : {}),
      ...backendEnvironmentRequestFields(submitted),
    };
    const token = tokenForRequest();
    if (token === null) return;
    const seq = ++runSeq.current;
    setRun({ kind: "loading" });
    try {
      const data = await postEstimate(request, token);
      if (seq !== runSeq.current) return; // superseded by a newer estimate, load or Clear
      // Compare only with a previous response for the same model, engine,
      // hardware and estimator identity; otherwise drop the comparison.
      setResult((previous) => ({
        data,
        submitted,
        comparison: previous ? compareResponses(previous.data, data) : null,
      }));
      setRun({ kind: "idle" });
    } catch (error) {
      if (seq !== runSeq.current) return;
      const apiError = error as ApiError;
      if (apiError.fields?.length) {
        const mapped: FieldErrors = {};
        for (const item of apiError.fields) {
          if (item.field in values) mapped[item.field as keyof FormValues] = item.message;
          if (item.field === TOKEN_HEADER) {
            setTokenError(item.message);
            setTokenOpen(true);
          }
        }
        setFieldErrors(mapped);
      }
      setRun({ kind: "error", error: apiError });
    }
  };

  if (profileError) {
    return (
      <div role="alert" className="rounded-lg border border-line bg-panel p-6">
        <p className="text-xs font-semibold uppercase tracking-wide text-bad">Estimate unavailable</p>
        <p className="mt-2 text-sm">{profileError.message}</p>
        <p className="mt-1 text-xs text-muted">
          The calculator needs its estimation service. No numbers are shown without it.
        </p>
        <button
          type="button"
          onClick={loadProfile}
          className="mt-4 rounded border border-line px-3 py-1.5 text-sm hover:border-accent"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!profile) {
    return (
      <div className="rounded-lg border border-line bg-panel p-6 text-sm text-muted" aria-busy="true">
        Loading calculator profile…
      </div>
    );
  }

  const limits = profile.limits;
  const loading = run.kind === "loading";
  const modelLoading = model.kind === "loading";
  // Resolved rows describe the last estimate; show them only for the same model.
  const matchingResolved =
    result && loadedModel && result.data.model.model_id === loadedModel.model_id &&
    result.data.model.revision === loadedModel.revision
      ? result.data.resolved_inputs
      : null;

  const changeAdvanced = (
    key:
      | "runtime_dtype"
      | "kv_cache_dtype"
      | "max_num_batched_tokens"
      | "vllm_batch_invariant"
      | "vllm_marlin_input_dtype"
      | "vllm_disabled_kernels",
    value: string,
  ) => {
    update(key)(value);
    if (key !== "runtime_dtype") {
      setKvResetNote(null);
      return;
    }
    const options = loadedModel?.settings;
    const runtime = value || options?.runtime_dtype.automatic_value || "";
    if (
      options &&
      values.kv_cache_dtype &&
      !(options.kv_cache_dtype.choices_by_runtime_dtype[runtime] ?? []).includes(values.kv_cache_dtype)
    ) {
      update("kv_cache_dtype")("");
      setKvResetNote(`KV cache dtype ${values.kv_cache_dtype} is not available with ${runtime}; it is back to automatic.`);
    } else {
      setKvResetNote(null);
    }
  };
  const contextMax = loadedModel?.context_limit;

  const errorBox = run.kind === "error" && isAccessError(run.error) ? (
    <div role="alert" className="rounded border border-bad/40 bg-bad-soft p-3 text-sm">
      <AccessError error={run.error} onEditToken={editToken} />
      {result && <p className="mt-1 text-xs text-muted">The result below is from your previous estimate.</p>}
      <button type="button" onClick={() => submit()} className="mt-2 rounded border border-line px-3 py-1.5 text-sm hover:border-accent">
        Retry
      </button>
    </div>
  ) : run.kind === "error" && (
    <div role="alert" className="rounded border border-bad/40 bg-bad-soft p-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-bad">
        {run.error.code === "invalid_request"
          ? "Check the inputs"
          : run.error.code === "model_unsupported"
            ? "Not supported by this calculator"
            : run.error.code === "request_blocked"
              ? "Request blocked by the browser"
              : "Estimate unavailable"}
      </p>
      <p className="mt-1 text-sm">{run.error.message}</p>
      {run.error.reason && <p className="mt-1 font-mono text-[11px] text-muted">{run.error.reason}</p>}
      <GuardDetails guard={run.error.guard} />
      {run.error.fields.length > 0 && (
        <ul className="mt-1 list-disc pl-5 text-sm text-muted">
          {run.error.fields.map((item, index) => (
            <li key={index}>
              {item.field}: {item.message}
            </li>
          ))}
        </ul>
      )}
      {result && <p className="mt-1 text-xs text-muted">The result below is from your previous estimate.</p>}
      <button type="button" onClick={() => submit()} className="mt-2 rounded border border-line px-3 py-1.5 text-sm hover:border-accent">
        Retry
      </button>
    </div>
  );

  return (
    <div className="space-y-4">
      <form onSubmit={submit} noValidate aria-label="Configuration" className="min-w-0 rounded-lg border border-line bg-panel p-3 sm:p-4">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-[minmax(0,2.2fr)_repeat(3,minmax(0,1fr))_auto] lg:items-end">
          <div className="min-w-0">
            <Field
              id="model_id"
              label="Hugging Face model"
              required
              compact
              inputMode="text"
              placeholder="owner/model-name"
              hint="A Hugging Face repository, owner/name. Gated or private ones need a token (below)."
              value={values.model_id}
              error={fieldErrors.model_id}
              onChange={update("model_id")}
            />
          </div>
          <Field
            id="available_vram_gib"
            label="Available VRAM"
            unit="GiB"
            required
            compact
            inputMode="decimal"
            placeholder={`up to ${limits.available_vram_gib.max}`}
            hint={`Memory you can allocate; not detected automatically. Up to ${limits.available_vram_gib.max} GiB.`}
            value={values.available_vram_gib}
            error={fieldErrors.available_vram_gib}
            onChange={update("available_vram_gib")}
          />
          <Field
            id="max_model_len"
            label="Max context"
            unit="tokens"
            compact
            inputMode="numeric"
            hint={
              contextMax
                ? `Longest request (prompt plus output). ${formatInt(limits.max_model_len.min)}–${formatInt(contextMax)}.`
                : "Longest request (prompt plus output). The limit comes from the selected model."
            }
            value={values.max_model_len}
            error={fieldErrors.max_model_len}
            onChange={update("max_model_len")}
          />
          <Field
            id="max_num_seqs"
            label="Concurrent requests"
            compact
            inputMode="numeric"
            hint={`The KV cache is sized for this many full-length requests. ${limits.max_num_seqs.min}–${limits.max_num_seqs.max}.`}
            value={values.max_num_seqs}
            error={fieldErrors.max_num_seqs}
            onChange={update("max_num_seqs")}
          />
          <button
            type="submit"
            disabled={loading || modelLoading || (!loadedModel && !values.model_id.trim())}
            className="min-h-10 rounded bg-accent px-4 text-sm font-medium text-white hover:opacity-90 disabled:opacity-60"
          >
            {loading ? "Estimating…" : modelLoading ? "Loading metadata…" : !loadedModel ? "Load model metadata" : result ? "Recalculate memory" : "Calculate memory"}
          </button>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
          {loadedModel && (
            <button
              type="button"
              disabled={modelLoading}
              onClick={() => loadModel(values.model_id, values.revision)}
              className="min-h-8 text-accent underline underline-offset-2 disabled:opacity-60"
            >
              Load model metadata
            </button>
          )}
          {profile.examples.map((example) => (
            <button key={example.model_id} type="button" disabled={modelLoading} onClick={() => pickExample(example)}
              className="min-h-8 text-muted underline decoration-line underline-offset-2 hover:text-ink">
              Example: {example.label}
            </button>
          ))}
          <span className="text-muted">
            {profile.hardware.label} · {profile.engine.label} <span className="text-xs">(fixed profile)</span>
          </span>
        </div>
        <HubTokenField
          open={tokenOpen}
          onToggle={setTokenOpen}
          value={hfToken}
          onChange={changeToken}
          onClear={clearToken}
          error={tokenError}
          modelPage={MODEL_ID.test(values.model_id.trim()) ? `https://huggingface.co/${values.model_id.trim()}` : null}
          inputRef={tokenInputRef}
        />
        {modelLoading && (
          <p className="mt-1 text-xs text-muted" aria-live="polite">
            Reading the model's config and checkpoint headers. A model seen for the first time can take up to a minute;
            no weights are downloaded.
          </p>
        )}
        {model.kind === "error" && isAccessError(model.error) && (
          <div role="alert" className="mt-2 rounded border border-bad/40 bg-bad-soft px-3 py-2 text-sm">
            <AccessError error={model.error} onEditToken={editToken} />
          </div>
        )}
        {model.kind === "error" && !isAccessError(model.error) && (
          <div role="alert" className="mt-2 rounded border border-bad/40 bg-bad-soft px-3 py-2 text-sm">
            <p className="font-medium text-bad">
              {model.error.code === "model_unsupported"
                ? "Not supported by this calculator"
                : model.error.code === "model_not_found"
                  ? "Model not found"
                  : model.error.code === "request_blocked"
                    ? "Request blocked by the browser"
                    : "Model unavailable"}
            </p>
            <p className="mt-1">{model.error.message}</p>
            {model.error.reason && <p className="mt-1 font-mono text-[11px] text-muted">{model.error.reason}</p>}
            <GuardDetails guard={model.error.guard} />
          </div>
        )}
        {modelInputsChanged && <p className="mt-1 text-xs text-warn">The model or revision changed. Load it to continue.</p>}
        <div className="mt-2 grid grid-cols-[minmax(0,1fr)] gap-2 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <AdvancedSettings
            open={advancedOpen}
            onToggle={setAdvancedOpen}
            values={{
              runtime_dtype: values.runtime_dtype,
              kv_cache_dtype: values.kv_cache_dtype,
              max_num_batched_tokens: values.max_num_batched_tokens,
              vllm_batch_invariant: values.vllm_batch_invariant,
              vllm_marlin_input_dtype: values.vllm_marlin_input_dtype,
              vllm_disabled_kernels: values.vllm_disabled_kernels,
            }}
            onChange={changeAdvanced}
            options={loadedModel?.settings ?? null}
            resolved={matchingResolved}
            errors={{
              runtime_dtype: fieldErrors.runtime_dtype,
              kv_cache_dtype: fieldErrors.kv_cache_dtype,
              max_num_batched_tokens: fieldErrors.max_num_batched_tokens,
              vllm_batch_invariant: fieldErrors.vllm_batch_invariant,
              vllm_marlin_input_dtype: fieldErrors.vllm_marlin_input_dtype,
              vllm_disabled_kernels: fieldErrors.vllm_disabled_kernels,
            }}
            revisionLabel={cleanRevision(values.revision).slice(0, 12)}
            revisionSlot={
              <div>
                <Field
                  id="revision"
                  label="Revision"
                  inputMode="text"
                  placeholder="main"
                  hint="Which commit of the model repository to read: a branch, tag or commit. It is pinned to an exact commit when the model loads; changing it needs Load model again."
                  value={values.revision}
                  error={fieldErrors.revision}
                  onChange={update("revision")}
                />
                {loadedModel && (
                  <p className="mt-1 text-xs text-muted">
                    Loaded commit: <span className="font-mono text-ink">{loadedModel.revision.slice(0, 12)}</span>
                    {values.revision.trim() && (
                      <button type="button" onClick={() => update("revision")("")} className="ml-2 min-h-8 text-accent underline underline-offset-2">
                        Use main
                      </button>
                    )}
                  </p>
                )}
              </div>
            }
          />
          {loadedModel && (
            <ModelCard
              model={loadedModel}
              weights={result && result.data.model.model_id === loadedModel.model_id && result.data.model.revision === loadedModel.revision
                ? result.data.explanation.weights
                : null}
            />
          )}
        </div>
        {kvResetNote && (
          <p role="status" className="mt-2 text-xs text-warn">
            {kvResetNote}
          </p>
        )}
      </form>

      <section aria-live="polite" aria-busy={loading} className="min-w-0 space-y-3">
        {errorBox}
        {!result && run.kind !== "error" && (
          <div className="rounded-lg border border-line bg-panel p-4 text-sm">
            <p className="font-semibold">{loading ? "Estimating…" : "No estimate yet"}</p>
            {!loading && (
              <p className="mt-1 text-muted">
                {loadedModel
                  ? `Ready: ${loadedModel.model_id} · ${formatBytes(loadedModel.checkpoint.total_bytes)} checkpoint. Enter your available VRAM, then estimate.`
                  : "Choose a Hugging Face model, enter your available VRAM, then estimate."}
              </p>
            )}
          </div>
        )}
        {result && (stale || loading) && (
          <div role="status" className="rounded border border-warn/40 bg-warn-soft px-3 py-2 text-sm text-warn">
            {loading
              ? "Recalculating… The values below are for your previous inputs."
              : "Inputs changed. The values below are for the previous inputs; recalculate to update them."}
          </div>
        )}
        {result && (
          <>
            <ResultSummary
              data={result.data}
              stale={stale || loading}
              comparison={stale || loading ? null : result.comparison}
              pendingInputs={stale && loadedModel ? pendingInputs : []}
              selected={selectedComponent}
              onSelect={setSelectedComponent}
              onShowCoverage={() => {
                setCoverageOpen(true);
                requestAnimationFrame(() =>
                  document.getElementById(coverageId)?.scrollIntoView({ behavior: "smooth", block: "start" }),
                );
              }}
              coverageOpen={coverageOpen}
              coverageId={coverageId}
            />
            <Playground
              data={result.data}
              stale={stale || loading}
              comparison={stale || loading ? null : result.comparison}
              selected={selectedComponent}
              coverageOpen={coverageOpen}
              onCoverageToggle={setCoverageOpen}
              coverageId={coverageId}
            />
          </>
        )}
      </section>
    </div>
  );
}
