// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import DeploymentWalkthrough from "../DeploymentWalkthrough";
import { offlineRuns, simulatedRuns, OfflineWalkthrough, type Run } from "./OfflineWalkthrough";
import { ReproductionCommand } from "./WalkthroughHeader";
import { recordedScenario } from "../../data/recordedDeployment";
import { act } from "react";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers(); });
beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});
function choose(id: string) {
  const run = (id.startsWith("apply-01/") ? simulatedRuns : offlineRuns).find(run => run.id === id.replace("apply-01/", ""))!;
  fireEvent.change(screen.getByRole("combobox", { name: "Model" }), { target: { value: run.request.model } });
  const picker = screen.queryByRole("combobox", { name: "Run" });
  if (picker) fireEvent.change(picker, { target: { value: run.runId } });
}
function card() { return screen.getByLabelText("Run facts"); }
function stage(name: string) {
  const nav = within(screen.getByRole("list", { name: "Deployment stages" }));
  fireEvent.click(nav.getByRole("button", { name: new RegExp(name) }));
}

it("derives distinct model options and retains every ordinary Qwen run with stable IDs", () => {
  render(<DeploymentWalkthrough />);
  const models = screen.getByRole("combobox", { name: "Model" });
  expect(within(models).getAllByRole("option").map(o => o.textContent)).toEqual([
    "Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct-AWQ", "Qwen3-30B-A3B", "gpt-oss-120b",
  ]);
  const runs = screen.getByRole("combobox", { name: "Run" });
  expect(within(runs).getAllByRole("option").map(o => o.textContent)).toEqual([
    "Historical deployment", "Baseline · Plan", "Expanded · Plan", "Baseline · Apply", "Expanded · Apply", "Auto tool choice · Apply",
  ]);
  expect((runs as HTMLSelectElement).value).toBe(recordedScenario.id);
  expect(offlineRuns.every(run => run.request.model === "Qwen/Qwen2.5-7B-Instruct")).toBe(true);
  for (const run of [...offlineRuns, ...simulatedRuns]) {
    choose((run.simulation ? "apply-01/" : "") + run.id);
    expect(screen.getByText(run.request.raw_request, { selector: "blockquote" })).toBeTruthy();
    expect(screen.getByText(run.model.revision.slice(0, 8) + "… · 40 hex chars")).toBeTruthy();
    expect(screen.getByRole("heading", { name: `Deploying ${run.request.model.split("/").at(-1)} on vLLM` })).toBeTruthy();
    expect(card().textContent).toContain(run.request.model);
    expect(card().textContent).toContain("A100-80GB");
    expect(screen.queryByRole("combobox", { name: "Run" }) !== null).toBe(run.request.model === "Qwen/Qwen2.5-7B-Instruct");
    expect(screen.queryByText("Compare Qwen2.5 baseline and expanded")).toBeNull();
    expect(screen.queryByLabelText("Include unchanged fields")).toBeNull();
    expect(screen.queryByText("Reproduce this run")).toBeNull();
  }
});

it("keeps the six facts synchronized across historical, baseline, expanded, Plan and Apply", () => {
  render(<DeploymentWalkthrough />);
  expect(within(card()).getAllByRole("term").map(e => e.textContent)).toEqual([
    "Model", "GPU", "Engine", "Context length", "Max concurrent sequences", "Mode",
  ]);
  expect(within(card()).getAllByRole("definition").map(e => e.textContent)).toEqual([
    "Qwen/Qwen2.5-7B-Instruct", "Not recorded", "vLLM", "4,096 tokens", "16", "Apply",
  ]);
  for (const [id, context, seqs, mode] of [
    ["qwen25-baseline", "4,096 tokens", "4", "Plan"], ["qwen25-expanded", "8,192 tokens", "8", "Plan"],
    ["apply-01/qwen25-baseline", "4,096 tokens", "4", "Apply"], ["apply-01/qwen25-expanded", "8,192 tokens", "8", "Apply"],
  ]) {
    choose(id);
    expect(within(card()).getAllByRole("definition").slice(3).map(e => e.textContent)).toEqual([context, seqs, mode]);
    fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
    expect(screen.getByText("Playback playing")).toBeTruthy();
    stage("Approve");
    expect(screen.getByText(mode === "Apply" ? "Simulated approval decision" : "Deployment approval · Not requested.")).toBeTruthy();
  }
});

it("edits only the release argument safely, uses the default when cleared and resets on selection", () => {
  const fetchSpy = vi.spyOn(globalThis, "fetch");
  render(<DeploymentWalkthrough />);
  fireEvent.click(screen.getByText("Reproduce this run"));
  const input = screen.getByRole("textbox", { name: "Release name" });
  expect((input as HTMLInputElement).value).toBe(recordedScenario.configuration.releaseName);
  const command = () => screen.getByText("Reproduce this run").closest("details")!.querySelector("code")!.textContent;
  const value = "team's $(touch /tmp/do-not-run); `whoami`";
  fireEvent.change(input, { target: { value } });
  expect(command()).toBe(recordedScenario.command.replace("'wenqian-qwen25-7b-gpu'", "'team'\"'\"'s $(touch /tmp/do-not-run); `whoami`'"));
  fireEvent.change(input, { target: { value: "" } });
  expect(command()).toBe(recordedScenario.command);
  fireEvent.change(input, { target: { value: "edited" } });
  choose("qwen25-baseline");
  fireEvent.change(screen.getByRole("combobox", { name: "Run" }), { target: { value: recordedScenario.id } });
  expect((screen.getByLabelText("Release name") as HTMLInputElement).value).toBe(recordedScenario.configuration.releaseName);
  expect(command()).toBe(recordedScenario.command);
  expect(fetchSpy).not.toHaveBeenCalled();
  fetchSpy.mockRestore();
});

it("preserves another recorded command's mode and arguments, including quoted flag-like request text", () => {
  const command = `agent plan "request --release-name fake" --release-name=other --context 8192`;
  render(<ReproductionCommand command={command} releaseName="other" />);
  fireEvent.change(screen.getByLabelText("Release name"), { target: { value: "new name" } });
  expect(document.querySelector("code")!.textContent).toBe(`agent plan "request --release-name fake" --release-name='new name' --context 8192`);
});

it("uses recorded engine and hardware evidence without defaulting unknown engines to vLLM", () => {
  const run: Run = { ...offlineRuns[0], plan: { ...offlineRuns[0].plan, engine: "sglang" }, resource: { ...offlineRuns[0].resource, gpu: "" } };
  render(<OfflineWalkthrough run={run} selector={null} />);
  expect(screen.getByRole("heading", { name: "Deploying Qwen2.5-7B-Instruct on SGLang" })).toBeTruthy();
  expect(within(card()).getByText("Not recorded")).toBeTruthy();
});

it("traces Base to its exact YAML token and chart-owned flags to the rendered command", async () => {
  render(<DeploymentWalkthrough />);
  choose("apply-01/qwen25-awq"); stage("Configure");
  await screen.findByLabelText("Generated YAML document");
  const selectField = (id: string) => fireEvent.click(document.querySelector('[data-anchor="input/' + id + '"]')!);
  selectField("--dtype");
  const doc = within(screen.getByLabelText("Generated YAML document"));
  expect(doc.getByRole("button", { name: /--dtype=float16/, pressed: true }).textContent).toBe("--dtype=float16");
  expect(doc.getAllByRole("button", { pressed: true })).toHaveLength(1);
  selectField("--port");
  const manifest = within(await screen.findByLabelText("Rendered manifest document"));
  expect(manifest.getByRole("button", { name: /--port=8000/, pressed: true }).textContent).toContain("--port=8000");
  expect(screen.getByText("No additions needed.")).toBeTruthy();
  expect(screen.getByText("Local manifest checks")).toBeTruthy();
});

it("preserves selector focus and stops apply playback at the recorded rejection", async () => {
  vi.useFakeTimers();
  render(<DeploymentWalkthrough />);
  const selector = screen.getByRole("combobox", { name: "Model" });
  selector.focus();
  fireEvent.change(selector, { target: { value: "Qwen/Qwen3-30B-A3B" } });
  expect(document.activeElement).toBe(screen.getByRole("combobox", { name: "Model" }));
  const nav = screen.getByRole("list", { name: "Deployment stages" });
  const before = nav.textContent;
  fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
  for (let i = 0; i < 5; i++) await act(async () => vi.advanceTimersByTime(1100));
  expect(screen.getByRole("heading", { name: "Deploy" })).toBeTruthy();
  expect(screen.getByText("Playback stopped")).toBeTruthy();
  expect(screen.getByText("Executed deployment inputs differ from the approved payload")).toBeTruthy();
  expect(nav.textContent).toBe(before);
});

it("traces both required automatic-choice settings from checked proposals to the two generated documents", async () => {
  render(<DeploymentWalkthrough />);
  choose("apply-01/qwen25-auto-tool-choice");
  expect(screen.getByText("Recorded deployment walkthrough")).toBeTruthy();
  expect(screen.getByText(/Accept chat completions with tool_choice=auto/)).toBeTruthy();
  stage("Configure");
  await screen.findByLabelText("Generated YAML document");
  for (const token of ["--enable-auto-tool-choice", "--tool-call-parser=hermes"]) {
    const inputs = within(screen.getByLabelText("Configuration inputs"));
    fireEvent.click(inputs.getByRole("button", { name: token }));
    const output = within(screen.getByLabelText("Generated YAML document"));
    expect(output.getByRole("button", { name: /Expert/, pressed: true }).textContent).toBe(token);
    const tabs = within(screen.getByRole("group", { name: "Output document" }));
    fireEvent.click(tabs.getByRole("button", { name: "Manifest" }));
    expect(within(screen.getByLabelText("Rendered manifest document")).getByRole("button", { name: /Expert/, pressed: true }).textContent).toBe(token);
    fireEvent.click(tabs.getByRole("button", { name: "Values" }));
  }
  expect(screen.getAllByText("Accepted").length).toBeGreaterThan(0);
  expect(screen.getByText("final launch reconciliation")).toBeTruthy();
}, 15000);

it("keeps simulated permission, a real execution rejection and unreached verification distinct during replay", async () => {
  render(<DeploymentWalkthrough />);
  choose("apply-01/qwen3-reasoning");
  const nav = screen.getByRole("list", { name: "Deployment stages" });
  const statuses = nav.textContent;
  fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
  stage("Approve");
  expect(screen.getByText("simulated_user_input")).toBeTruthy();
  expect(within(screen.getByRole("region", { name: "Approve" })).getByText("Chart SHA-256")).toBeTruthy();
  stage("Deploy");
  expect(screen.getByText("tools.sandbox.deploy_model")).toBeTruthy();
  expect(screen.getByText("fit", { selector: "dd" })).toBeTruthy();
  stage("Verify");
  expect(screen.getByText("Not reached. The run stopped at Deploy.")).toBeTruthy();
  expect(nav.textContent).toBe(statuses);
  stage("Configure");
  await screen.findByLabelText("Generated YAML document");
  expect(screen.getByText("Optional")).toBeTruthy();
  expect(within(screen.getByLabelText("Configuration inputs")).getByRole("button", { name: "--reasoning-parser=qwen3" })).toBeTruthy();
  expect(within(screen.getByLabelText("Generated YAML document")).queryByRole("button", { name: /reasoning-parser/ })).toBeNull();
});
