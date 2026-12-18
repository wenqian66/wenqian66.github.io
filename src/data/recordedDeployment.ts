/**
 * Sanitized, static replay data. This module is never hydrated from a service.
 *
 * Primary recording:
 *   ai_infra_agent/records/predictions.jsonl line 25
 *   deployment_id=wenqian-qwen25-7b-gpu, timestamp=2026-10-26T21:21:27.613896Z
 * Startup evidence:
 *   ai_infra_agent/records/deployments/wenqian-qwen25-7b-gpu/
 *   startup-49b52e7a-f8f6-4a1b-a0e3-5a605cb3e696-vllm-attempt0.log
 * Identity references:
 *   tests/fixtures/hf_configs/Qwen2.5-7B-Instruct_a09a3545.json
 *   schemas/vllm-c291476...c51ae1.json
 *
 * Raw logs, pod IPs, process IDs, UUIDs, host paths, and auth-related fields are
 * intentionally omitted. Missing apply artifacts stay null instead of being
 * reconstructed from later runtime evidence.
 */

export type StageState = "Pending" | "Active" | "Passed" | "Skipped" | "Blocked" | "Failed" | "Unavailable";
export type PlaybackState = "Idle" | "Playing" | "Paused" | "Waiting for recorded approval" | "Completed" | "Failed";
export type Provenance =
  | "User supplied"
  | "CLI flag"
  | "LLM draft"
  | "Deterministically verified"
  | "Hugging Face evidence"
  | "Image schema"
  | "Fleet evidence"
  | "Measured history"
  | "Plan derived"
  | "Expert proposed"
  | "Human approved"
  | "Runtime observed";

export interface RecordedScenario {
  id: string;
  request: string;
  command: string;
  configuration: {
    model: string; gpu: string | null; engine: string; context: number;
    maxSequences: number; mode: "Plan" | "Apply"; releaseName: string;
  };
  finalState: string;
  stages: Array<{ id: string; label: string; state: StageState }>;
  approval: { result: "accepted" | "denied" | "unavailable"; payload: null };
}

export const CLI_COMMAND = `PYTHONPATH=. python -m agent apply \\
  --kube-context dsrs-naboo \\
  --release-name 'wenqian-qwen25-7b-gpu' \\
  --image 'vllm/vllm-openai:v0.29.0@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1' \\
  "Deploy Qwen/Qwen2.5-7B-Instruct on dsrs-naboo-worker-a100-01 with vllm, context 4096, max_num_seqs 16"`;

export const recordedScenario: RecordedScenario = {
  id: "qwen25-7b-2026-10-26",
  request: "Deploy Qwen/Qwen2.5-7B-Instruct on dsrs-naboo-worker-a100-01 with vllm, context 4096, max_num_seqs 16",
  command: CLI_COMMAND,
  configuration: {
    model: "Qwen/Qwen2.5-7B-Instruct", gpu: null, engine: "vllm",
    context: 4096, maxSequences: 16, mode: "Apply", releaseName: "wenqian-qwen25-7b-gpu",
  },
  finalState: "Recording incomplete",
  stages: [
    { id: "request", label: "Request", state: "Passed" },
    { id: "plan", label: "Plan", state: "Unavailable" },
    { id: "configure", label: "Configure", state: "Unavailable" },
    { id: "approve", label: "Approve", state: "Unavailable" },
    { id: "deploy", label: "Deploy", state: "Unavailable" },
    { id: "verify", label: "Verify", state: "Unavailable" },
  ],
  approval: { result: "unavailable", payload: null },
};

export const provenanceLegend: Array<{ label: Provenance; symbol: string }> = [
  { label: "User supplied", symbol: "U" },
  { label: "CLI flag", symbol: "C" },
  { label: "LLM draft", symbol: "L" },
  { label: "Deterministically verified", symbol: "D" },
  { label: "Hugging Face evidence", symbol: "H" },
  { label: "Image schema", symbol: "I" },
  { label: "Fleet evidence", symbol: "F" },
  { label: "Measured history", symbol: "M" },
  { label: "Plan derived", symbol: "P" },
  { label: "Expert proposed", symbol: "E" },
  { label: "Human approved", symbol: "A" },
  { label: "Runtime observed", symbol: "R" },
];

export const verifiedFields = [
  { label: "Model", value: "Qwen/Qwen2.5-7B-Instruct", provenance: "Deterministically verified" as Provenance, source: "Pinned Hugging Face identity", resolution: "user supplied, then verified" },
  { label: "Target node", value: "dsrs-naboo-worker-a100-01", provenance: "User supplied" as Provenance, source: "Fleet verification not retained", resolution: "user supplied, unverified in recording" },
  { label: "Engine", value: "vLLM", provenance: "User supplied" as Provenance, source: "Explicit request", resolution: "user supplied" },
  { label: "Context", value: "4,096", provenance: "Deterministically verified" as Provenance, source: "Runtime startup configuration", resolution: "user supplied, then observed" },
  { label: "Maximum sequences", value: "16", provenance: "Deterministically verified" as Provenance, source: "Runtime startup configuration", resolution: "user supplied, then observed" },
];

export const launchArguments = [
  { flag: "--max-model-len", value: "4096", group: "User supplied", provenance: "User supplied" as Provenance, validation: "Observed at runtime", source: "Startup log", resourceChanging: true },
  { flag: "--max-num-seqs", value: "16", group: "User supplied", provenance: "User supplied" as Provenance, validation: "Observed at runtime", source: "Startup log", resourceChanging: true },
  { flag: "--served-model-name", value: "Qwen/Qwen2.5-7B-Instruct", group: "Base engine arguments", provenance: "Plan derived" as Provenance, validation: "Observed at runtime", source: "Base vLLM argument builder and startup log", resourceChanging: false },
  { flag: "--revision", value: "a09a35458c702b33eeacc393d103063234e8bc28", group: "Plan derived", provenance: "Plan derived" as Provenance, validation: "Pinned identity observed", source: "Prediction record and startup log", resourceChanging: false },
  { flag: "--dtype", value: "bfloat16", group: "Plan derived", provenance: "Plan derived" as Provenance, validation: "Observed at runtime", source: "HF config and startup log", resourceChanging: true },
  { flag: "--kv-cache-memory-bytes", value: "3758096384", group: "Plan derived", provenance: "Plan derived" as Provenance, validation: "Observed at runtime", source: "Prediction record and startup log", resourceChanging: true },
  { flag: "--tensor-parallel-size", value: "1", group: "Plan derived", provenance: "Plan derived" as Provenance, validation: "Observed at runtime", source: "Startup log", resourceChanging: true },
];

export const deployEvents = [
  { time: "21:20:04", label: "Runtime process started", status: "Observed", evidence: "vLLM 0.29.0 announced the Qwen model and pinned revision.", resource: "wenqian-qwen25-7b-gpu" },
  { time: "21:20:22", label: "Model loading started", status: "Observed", evidence: "The runtime began loading four safetensors shards.", resource: "Qwen/Qwen2.5-7B-Instruct" },
  { time: "21:21:09", label: "Model loading completed", status: "Observed", evidence: "14.29 GiB loaded in 47.41 seconds.", resource: "vLLM worker" },
  { time: "21:21:12", label: "KV cache allocated", status: "Observed", evidence: "3.5 GiB budget, 65,536 tokens, 16.00x concurrency at 4,096 tokens.", resource: "GPU KV cache" },
  { time: "21:21:20", label: "Server startup completed", status: "Observed", evidence: "The application reported startup complete and exposed the health route.", resource: "vLLM API server" },
  { time: "21:21:20", label: "Startup health probe returned", status: "Observed", evidence: "GET /health returned HTTP 200. This is startup evidence, not retained run_eval evidence.", resource: "health endpoint" },
];
