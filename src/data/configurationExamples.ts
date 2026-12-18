// Only the offline capture harness writes configurationCaptures.json.
import captures from "./configurationCaptures.json";

export const assemblySteps = ["Inputs", "Base arguments", "Expert validation", "Combined configuration", "YAML generation"] as const;
export const exampleLabels = {
  addition: "Validated Expert addition",
  base: "Base configuration only",
  conflict: "Conflicting context",
} as const;
export type ExampleId = keyof typeof exampleLabels;
export type Contribution = "Base" | "Expert";
export interface ConfigItem {
  id: string;
  name: string;
  value: string;
  origin: Contribution;
  source: string;
  operation: string;
  validation: string;
  representation: string;
  // The builder includes listener settings that the chart owns at launch.
  chartManaged?: boolean;
  disposition?: "Accepted" | "Blocked" | "Optional" | "Rejected" | "Already satisfied" | "Pending refit";
  group?: string;
  quote?: string;
  modelQuote?: string;
}
type Capture = (typeof captures)[number];
export interface OutputFragment {
  id: string;
  item: string;
  line: number;
  start: number;
  end: number;
  value: string | boolean;
}

export interface CommandToken { text: string; value: string }

export interface AssemblyTrace {
  id: string;
  evidence: string;
  context: number;
  base: ConfigItem[];
  expert: ConfigItem[];
  combinedArguments: { item: string; value: string }[];
  outcome: string;
  finalPlan: { artifact_repo: string; node: string; image: string; ingress_enabled: boolean } | null;
  yaml: string | null;
  fragments: OutputFragment[];
  recording?: {
    command?: CommandToken[];
    highlights?: string[];
    source: string | null;
    summary: string;
    zeroEvidence?: { source_path: string; source_text: string; reason: string };
    manifest: string | null;
    commandFragments: OutputFragment[];
    refits: { reason: string; changes: string[] }[];
  };
}

export interface ConfigurationExample extends AssemblyTrace {
  id: ExampleId;
  label: string;
  baseArgs: Capture["currentArgs"];
  finalArgs: string[] | null;
  outcome: "Generated" | "CONFIG_NEEDS_REVIEW";
  finalPlan: Capture["finalPlan"];
  values: Capture["values"];
}

const argumentSources: Record<keyof Capture["currentArgs"], [string, string, string]> = {
  "--served-model-name": ["Served name", "DeployPlan.canonical_served_name", "Sets the name exposed by the API."],
  "--host": ["Listen address", "_vllm_engine_args", "The builder sets the address. The chart supplies it in the launch command."],
  "--port": ["Listen port", "_vllm_engine_args", "The builder sets the port. The chart supplies it in the launch command."],
  "--max-model-len": ["Context", "DeployPlan.max_model_len", "Turns the context limit in tokens into a vLLM argument."],
  "--tensor-parallel-size": ["Tensor parallelism", "DeployPlan.tensor_parallel", "Sets the number of tensor-parallel ranks."],
  "--gpu-memory-utilization": ["GPU utilization", "DeployPlan.gpu_memory_utilization", "Profiling mode uses the plan’s utilization fraction."],
  "--dtype": ["Runtime dtype", "DeployPlan.dtype", "Writes the long-form precision name into the argument list."],
  "--revision": ["Model revision", "DeployPlan.artifact_revision", "Pins the artifact revision with a separate engine argument."],
};

function describeCapture(capture: Capture): ConfigurationExample {
  const id = capture.case as ExampleId;
  const { inputs, currentArgs } = capture;
  function field(id: string, name: string, value: string, source: string, operation: string, validation: string): ConfigItem {
    return { id, name, value, origin: "Base", source, operation, validation, representation: value };
  }
  const base = [
    field("model", "Model", inputs.model, "DeployPlan.artifact_repo", "Copies the artifact ID to MODEL. The chart passes it positionally after vllm serve.", "Config and artifact identities match."),
    ...Object.entries(currentArgs).map(([flag, value]): ConfigItem => {
      const [name, source, operation] = argumentSources[flag as keyof typeof argumentSources];
      const chartManaged = flag === "--host" || flag === "--port";
      const validation = flag === "--max-model-len" ? "Positive and within the fixture’s 8192-token limit."
        : chartManaged ? "Chart-managed argument, excluded from EXTRA_ARGS."
        : "Present in the deterministic Base argument dictionary.";
      return { ...field(flag, name, String(value), source, operation, validation), representation: flag + "=" + value, chartManaged };
    }),
    field("node", "Node", inputs.node, "DeployPlan.node", "Copies the fixture placement into nodeName.", "Fixed fixture placement."),
    field("ingress", "Ingress", String(inputs.ingress), "DeployPlan.ingress_enabled", "Writes the ingress switch as a YAML boolean.", "Disabled with no ingress host."),
    field("image", "Engine image", inputs.image, "DeployPlan.image", "Splits the pinned reference into repository and tag with digest.", "Digest-pinned vLLM image."),
  ];
  const blocked = capture.resolverStatus === "needs-review";
  const acceptedFlags: readonly string[] = capture.acceptedFlags;
  const expert = capture.proposal.map((record): ConfigItem => ({
    id: blocked ? "expert-context" : "expert-format",
    name: blocked ? "Proposed context" : "Chat template format",
    origin: "Expert", source: record.source_path, value: String(record.value),
    representation: record.name + "=" + record.value,
    operation: blocked ? "Requests a new value for the Base plan’s context." : "Adds a required format for the synthetic chat template.",
    validation: blocked ? capture.unresolved[0].reason : "Quoted fixture requirement matches the evidence. The pinned schema permits string. No capacity recheck is required.",
    quote: record.source_text,
    disposition: acceptedFlags.includes(record.name + "=" + record.value) ? "Accepted" : "Blocked",
  }));
  // Pair captured writer coordinates with the actual typed Helm scalars.
  // The blocked capture has no fields and cannot supply a combined list.
  const values = capture.values;
  const scalars = new Map<string, string | boolean>();
  if (values) {
    scalars.set("config.MODEL", values.config.MODEL);
    values.config.EXTRA_ARGS.forEach((arg, index) => scalars.set(`config.EXTRA_ARGS[${index}]`, arg));
    scalars.set("nodeName", values.nodeName);
    scalars.set("ingress.enabled", values.ingress.enabled);
    scalars.set("image.repository", values.image.repository);
    scalars.set("image.tag", values.image.tag);
  }
  const fragments = capture.fragments.map(part => ({ ...part, value: scalars.get(part.id)! }));
  const combinedArguments = (values?.config.EXTRA_ARGS ?? []).map((value, index) => ({
    item: fragments.find(part => part.id === `config.EXTRA_ARGS[${index}]`)!.item, value,
  }));
  return {
    id, label: exampleLabels[id], evidence: "Synthetic validated fixture", context: capture.context, base, expert,
    baseArgs: currentArgs, finalArgs: capture.values?.config.EXTRA_ARGS ?? null,
    outcome: blocked ? "CONFIG_NEEDS_REVIEW" : "Generated", finalPlan: capture.finalPlan,
    values, yaml: capture.yaml, fragments, combinedArguments,
  };
}
export const configurationExamples = captures.map(describeCapture);

export function compactValue(value: string) {
  return value.replace(/([a-f0-9]{8})[a-f0-9]{30,}/g, "$1…");
}
