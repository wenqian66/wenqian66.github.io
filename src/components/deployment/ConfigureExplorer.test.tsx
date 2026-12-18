// @vitest-environment jsdom
import { act } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { configurationExamples } from "../../data/configurationExamples";
import { recordedScenario } from "../../data/recordedDeployment";
import DeploymentWalkthrough from "../DeploymentWalkthrough";
import { ConfigureExplorer } from "./ConfigureExplorer";

const revision = "b".repeat(40);
const digest = "sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1";
const format = "--chat-template-content-format=string";
function baseArgs(context: number) {
  return ["--served-model-name=chat", `--max-model-len=${context}`, "--tensor-parallel-size=1",
    "--gpu-memory-utilization=0.9", "--dtype=bfloat16", `--revision=${revision}`];
}
const button = (name: string | RegExp) => screen.getByRole("button", { name });
const controls = () => within(screen.getByRole("group", { name: "Assembly controls" }));
const click = (name: string) => fireEvent.click(controls().getByRole("button", { name }));
const select = (name: string, value: string) => fireEvent.change(screen.getByRole("combobox", { name }), { target: { value } });
const tick = (ms: number) => act(() => vi.advanceTimersByTime(ms));
const progress = () => screen.getByRole("status").textContent;
const details = () => within(screen.getByRole("region", { name: "Selected configuration item" }));

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.useFakeTimers();
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it.each(configurationExamples.filter(example => example.yaml))("captures exact per-model values and one YAML document for $id / $context", example => {
  const args = baseArgs(example.context);
  if (example.id === "addition") args.push(format);
  expect(example.finalArgs).toEqual(args);
  expect(example.combinedArguments.map(arg => arg.value)).toEqual(args);
  expect(example.baseArgs["--host"]).toBe("0.0.0.0");
  expect(example.baseArgs["--port"]).toBe(8000);
  expect(example.finalPlan?.extra_launch_flags).toEqual(example.id === "addition" ? [format] : []);
  expect(example.values).toEqual({
    config: { MODEL: "example/chat", EXTRA_ARGS: args }, nodeName: "worker-a", ingress: { enabled: false },
    image: { repository: "vllm/vllm-openai", tag: "v0.29.0@" + digest },
  });
  expect(example.yaml).toBe([
    "# example/chat via vllm", `# node: worker-a · gpu_mem_util: 0.9 · ctx: ${example.context}`,
    "config:", "  MODEL: example/chat", "  EXTRA_ARGS:", ...args.map(arg => "  - " + arg), "nodeName: worker-a",
    "ingress:", "  enabled: false", "image:", "  repository: vllm/vllm-openai", "  tag: v0.29.0@" + digest, "",
  ].join("\n"));
  const mapped = example.fragments.filter(part => part.id.startsWith("config.EXTRA_ARGS"));
  expect(mapped.map(part => example.yaml!.split("\n")[part.line - 1].slice(part.start, part.end))).toEqual(args);
  expect(mapped.map(part => part.value)).toEqual(args);
  expect(example.fragments.find(part => part.id === "ingress.enabled")?.value).toBe(false);
  expect(mapped.map(part => part.item)).toEqual(args.map(arg => arg === format ? "expert-format" : arg.split("=")[0]));
});

it("stops the plan-owned context proposal at validation and never writes a replacement or fallback", () => {
  const example = configurationExamples.find(item => item.id === "conflict")!;
  expect(example.expert[0]).toMatchObject({ disposition: "Blocked", representation: "--max-model-len=8192",
    validation: "--max-model-len is driver-generated; resolver must not suggest it" });
  expect(example).toMatchObject({ outcome: "CONFIG_NEEDS_REVIEW", finalPlan: null, values: null, yaml: null, finalArgs: null, fragments: [] });
  render(<ConfigureExplorer reducedMotion={false} />);
  select("Example", "conflict");
  click("Play assembly");
  tick(2000); tick(2000); tick(12000);
  expect(progress()).toContain("Step 3 of 5. Expert validation. Blocked.");
  expect((button("YAML generation") as HTMLButtonElement).disabled).toBe(true);
  expect((controls().getByRole("button", { name: "Next step" }) as HTMLButtonElement).disabled).toBe(true);
  expect(screen.getByText("Generation blocked")).toBeTruthy();
  expect(document.querySelector('[data-anchor="combined/expert-context"]')).toBeNull();
  expect(screen.queryByLabelText("Generated YAML document")).toBeNull();
});

it("traces each YAML argument to its own input, accepted location and validation evidence", () => {
  render(<ConfigureExplorer reducedMotion={false} />);
  fireEvent.click(button("YAML generation"));
  fireEvent.click(button("config.EXTRA_ARGS[6], " + format + ", Expert"));
  expect(details().getByRole("heading").textContent).toBe("Chat template format");
  expect(details().getByText("fixture/model-card")).toBeTruthy();
  expect(details().getByText(/pinned schema permits string/)).toBeTruthy();
  expect(details().getByText("config.EXTRA_ARGS[6]")).toBeTruthy();
  fireEvent.click(button("config.EXTRA_ARGS[1], --max-model-len=4096, Base"));
  expect(button("Context4096").getAttribute("aria-pressed")).toBe("true");
  expect(details().getByText("DeployPlan.max_model_len")).toBeTruthy();
  expect(button("config.EXTRA_ARGS[6], " + format + ", Expert").getAttribute("aria-pressed")).toBe("false");
});

it("switches to the verified context and clears the previous selection, outcome and timer", () => {
  render(<ConfigureExplorer reducedMotion={false} />);
  fireEvent.click(button("Expert validation"));
  click("Play assembly");
  select("Context", "8192");
  tick(8000);
  expect(progress()).toContain("Step 1 of 5");
  expect(details().getByRole("heading").textContent).toBe("Trace a value");
  expect(screen.queryByText("Accepted")).toBeNull();
  fireEvent.click(button("YAML generation"));
  expect(button("config.EXTRA_ARGS[1], --max-model-len=8192, Base")).toBeTruthy();
  expect(screen.queryByText("--max-model-len=4096")).toBeNull();
});

it("cancels in-flight spatial transfers and the playback clock on example change", () => {
  const cancel = vi.fn();
  const original = HTMLElement.prototype.animate;
  HTMLElement.prototype.animate = vi.fn(() => ({ cancel }) as unknown as Animation);
  try {
    render(<ConfigureExplorer reducedMotion={false} />);
    click("Play assembly"); tick(2000);
    expect(HTMLElement.prototype.animate).toHaveBeenCalled();
    select("Example", "base");
    expect(cancel).toHaveBeenCalled();
    tick(8000);
    expect(progress()).toContain("Step 1 of 5");
    expect(document.querySelectorAll(".assembly-transfer")).toHaveLength(0);
    expect(screen.queryByText(format)).toBeNull();
  } finally {
    if (original) HTMLElement.prototype.animate = original;
    else Reflect.deleteProperty(HTMLElement.prototype, "animate");
  }
});

it.each([false, true])("pauses, resumes, steps once and restarts with reduced motion %s", reducedMotion => {
  render(<ConfigureExplorer reducedMotion={reducedMotion} />);
  click("Play assembly"); tick(2000); click("Pause"); tick(9000);
  expect(progress()).toContain("Step 2 of 5");
  click("Play assembly"); tick(2000);
  expect(progress()).toContain("Step 3 of 5. Expert validation. Accepted.");
  click("Next step"); tick(8000);
  expect(progress()).toContain("Step 4 of 5");
  click("Play assembly"); tick(2000);
  expect(button("config.EXTRA_ARGS[6], " + format + ", Expert")).toBeTruthy();
  expect(vi.getTimerCount()).toBe(0);
  click("Restart");
  expect(progress()).toContain("Step 1 of 5");
  expect(screen.queryByLabelText("Generated YAML document")).toBeNull();
});

it("unmounts the local clock on leaving Configure and keeps recorded artifacts independent", () => {
  render(<DeploymentWalkthrough scenario={recordedScenario} />);
  fireEvent.click(button(/3Configure/));
  expect(screen.getByText("Interactive example")).toBeTruthy();
  click("Play assembly"); tick(2000);
  fireEvent.click(button("Next stage"));
  expect(vi.getTimerCount()).toBe(0);
  fireEvent.click(button("Previous stage"));
  expect(progress()).toContain("Step 1 of 5");
  fireEvent.click(button("YAML generation"));
  fireEvent.click(screen.getByRole("tab", { name: "Recorded arguments" }));
  expect(screen.queryByText(format)).toBeNull();
  expect(screen.getByText("Recorded: Unavailable")).toBeTruthy();
  fireEvent.click(screen.getByRole("tab", { name: "Generated values" }));
  expect(screen.getByText("Generated values was not retained for this recording.")).toBeTruthy();
});

it("enters recorded arguments on replay and transfers clock ownership when exploring or resuming", () => {
  render(<DeploymentWalkthrough scenario={recordedScenario} />);
  fireEvent.click(button("Replay deployment")); tick(850); tick(850);
  expect(screen.getByRole("tab", { name: "Recorded arguments" }).getAttribute("aria-selected")).toBe("true");
  fireEvent.click(screen.getByRole("tab", { name: "Explore configuration" }));
  expect(screen.getByText("Playback: Paused")).toBeTruthy();
  click("Play assembly"); tick(2000);
  fireEvent.click(button("Resume"));
  expect(screen.queryByRole("group", { name: "Assembly controls" })).toBeNull();
  tick(850);
  expect(screen.getByRole("heading", { name: "Approve" })).toBeTruthy();
});
