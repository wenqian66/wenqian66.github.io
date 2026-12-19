// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import DeploymentWalkthrough from "../DeploymentWalkthrough";
import fixtures from "./__fixtures__/successfulApply.json";
import { catalogRuns, offlineRuns, simulatedRuns, OfflineWalkthrough, type Run } from "./OfflineWalkthrough";
import { ReproductionCommand } from "./WalkthroughHeader";
import { recordedScenario } from "../../data/recordedDeployment";
import basicDocuments from "../../data/offlineWalkthrough/simulation/catalog/documents/qwen25-expanded.json";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers(); });
beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});
function originalApply(id: string) {
  const run = simulatedRuns.find(r => r.id === id)!;
  return render(<OfflineWalkthrough run={run} selector={null} />);
}
function card() { return screen.getByLabelText("Run facts"); }
function stage(name: string) {
  const nav = within(screen.getByRole("list", { name: "Deployment stages" }));
  fireEvent.click(nav.getByRole("button", { name: new RegExp(name) }));
}
async function openYaml() {
  fireEvent.click(await screen.findByRole("button", { name: "YAML generation" }));
}

it("selects Basic for each model and synchronizes all six stages with the selected attempt", () => {
  render(<DeploymentWalkthrough />);
  expect(within(screen.getByLabelText("Model")).getAllByRole("option")).toHaveLength(4);
  for (const model of new Set(catalogRuns.map(r => r.request.model))) {
    const cases = catalogRuns.filter(r => r.request.model === model);
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: model } });
    const picker = screen.queryByLabelText("Run", { selector: "select" });
    expect(Boolean(picker)).toBe(cases.length > 1);
    if (picker) {
      expect((picker as HTMLSelectElement).selectedOptions[0].text).toBe("Basic");
      expect(within(picker).getAllByRole("option").map(o => o.textContent)).toEqual(cases.map(r => r.caseLabel));
    }
    for (const run of cases) {
      if (picker) fireEvent.change(screen.getByRole("combobox", {name: "Run"}), {target: {value: run.runId}});
      expect(card().textContent).toContain(run.request.context.toLocaleString("en-US") + " tokens");
      expect(card().textContent).toContain(model);
      expect(screen.getAllByText("Recorded deployment walkthrough")).toHaveLength(1);
      const requestText = run.request.raw_request.replace(" Use it for ordinary chat.", "");
      const command = screen.getByText("Reproduce this run").closest("details")!.querySelector("code")!.textContent!;
      expect(command).toContain(requestText);
      expect(command).not.toContain("Use it for ordinary chat.");
      const labels = ["Verified", "Plan recorded", "Verified", "Awaiting approval", "Deployed", "Ready"];
      for (const [index, name] of ["Request", "Plan", "Configure", "Approve", "Deploy", "Verify"].entries()) {
        stage(name);
        const region = screen.getByRole("region", {name});
        if (name === "Request") expect(region.querySelector("blockquote")?.textContent).toBe(requestText);
        if (name === "Approve") {
          expect(within(region).getByText("dsrs-naboo-worker-a100-04", { selector: "dd" })).toBeTruthy();
          const review = within(region);
          if (!run.request.feature_request) expect(review.getByText(requestText)).toBeTruthy();
          expect(review.getByText(run.simulation!.approval!.release_name)).toBeTruthy();
          expect(review.getByText(run.plan.runtime_dtype + " / " + run.plan.kv_cache_dtype)).toBeTruthy();
          expect(review.getByText(run.model.schema.engine_version, { exact: false })).toBeTruthy();
          expect(review.getByRole("heading", { name: "Review deployment" })).toBeTruthy();
          expect(region.textContent).not.toContain("offline-a100-node");
          const flags = run.configuration.expert.filter(item => item.disposition === "Accepted");
          expect(Boolean(review.queryByRole("heading", { name: /Validated settings/ }))).toBe(flags.length > 0);
          for (const item of flags) expect(review.getByText(item.representation)).toBeTruthy();
        }
        if (name === "Deploy") {
          const panel = within(region);
          const approval = run.simulation!.approval!;
          expect(panel.getByText(approval.release_name)).toBeTruthy();
          expect(panel.getByText(approval.fileCount + " files in /models")).toBeTruthy();
          expect(panel.getByText("@" + approval.pinned_revision.slice(0, 12))).toBeTruthy();
          const disclosure = panel.getByText("View installed container command").closest("details")!;
          expect(disclosure.open).toBe(false);
          expect(disclosure.querySelector("code")?.textContent).toBe(run.simulation!.success!.installedCommand!.map(token => token.text).join(" "));
        }
        if (name === "Verify") {
          const panel = within(region);
          expect(panel.getByText("3 of 3 checks passed")).toBeTruthy();
          expect(panel.getByText(model, { selector: "code" })).toBeTruthy();
          if (run.id === "qwen3-reasoning") {
            for (const value of ["What is two plus two?", "Two pairs make four.", "4"]) expect(panel.getByText(value)).toBeTruthy();
          } else if (run.id === "qwen25-tool") {
            expect(panel.getByText("Call lookup with city Oslo.")).toBeTruthy();
            expect(panel.getByText('lookup(city="Oslo")')).toBeTruthy();
          } else {
            expect(panel.getByText("Reply with OK.")).toBeTruthy();
            expect(panel.getByText("Simulated OK")).toBeTruthy();
          }
        }
        expect(run.status).toBe("READY");
        expect(region.querySelector("header > span")?.textContent).toBe(labels[index]);
        const current = screen.getByRole("list", { name: "Deployment stages" }).querySelector('[aria-current="step"]');
        expect(current?.textContent).toBe((index + 1) + name + labels[index]);
        if (name === "Approve") fireEvent.click(within(region).getByRole("button", { name: "Approve" }));
      }
    }
  }
});

it("edits only the release argument safely, uses the default when cleared and resets on selection", () => {
  const fetchSpy = vi.spyOn(globalThis, "fetch");
  render(<DeploymentWalkthrough scenario={recordedScenario} />);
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
  fireEvent.change(screen.getByRole("combobox", { name: "Model" }), { target: { value: catalogRuns[3].request.model } });
  expect(screen.queryByLabelText("Release name")).toBeNull();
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
  originalApply("qwen25-awq"); stage("Configure");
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
  expect(screen.getByText("Manifest checks")).toBeTruthy();
});

it("preserves model selector focus after switching to a single-run model", () => {
  render(<DeploymentWalkthrough />);
  const selector = screen.getByRole("combobox", { name: "Model" });
  selector.focus();
  fireEvent.change(selector, {target: {value: catalogRuns[3].request.model}});
  expect(document.activeElement).toBe(screen.getByRole("combobox", {name: "Model"}));
});

it("traces both required automatic-choice settings from checked proposals to the two generated documents", async () => {
  render(<DeploymentWalkthrough />);
  const run = catalogRuns.find(entry => entry.id === "qwen25-tool")!;
  fireEvent.change(screen.getByRole("combobox", { name: "Run" }), { target: { value: run.runId } });
  const snippet = screen.getByRole("group", {name: "Deployment arguments"});
  expect(snippet.textContent).toBe("--intended-feature tool_calling \\");
  const reproduction = screen.getByText("Reproduce this run").closest("details")!;
  expect(reproduction.open).toBe(false);
  const command = reproduction.querySelector("code")!.textContent!;
  for (const token of ["PYTHONPATH=. python -m agent apply", snippet.textContent!, run.request.raw_request.replace(" Use it for ordinary chat.", ""), run.request.image]) {
    expect(command).toContain(token);
  }
  stage("Configure");
  await openYaml();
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
  originalApply("qwen3-reasoning");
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

it.each(fixtures)("renders approval, installed command and bounded response for success fixture $run.id", async fixture => {
  const run = fixture.run as Run;
  render(<OfflineWalkthrough run={run} documents={fixture.documents} selector={null} />);
  expect(screen.getByText("Success layout test fixture")).toBeTruthy();
  const expected = run.configuration.command!.map(t => t.text).join(" ");
  const highlights = run.caseLabel === "Tool calling" ? ['"--enable-auto-tool-choice"', '"--tool-call-parser=hermes"']
    : run.caseLabel === "Separate reasoning output" ? ['"--reasoning-parser=qwen3"']
    : run.caseLabel === "FP16 runtime" ? ['"--dtype=float16"'] : [];
  for (const [name, title] of [["Configure", "Rendered container command"], ["Deploy", "Installed container command"]]) {
    if (name === "Deploy") {
      stage("Approve");
      fireEvent.click(within(screen.getByRole("region", {name: "Approve"})).getByRole("button", {name: "Approve"}));
    } else {
      stage(name);
      await openYaml();
    }
    const command = await screen.findByRole("region", {name: title});
    expect(command.querySelector("code")?.textContent).toBe(expected);
    expect([...command.querySelectorAll("mark")].map(m => m.textContent)).toEqual(highlights);
  }
  expect(screen.getByText("Installed manifest checked")).toBeTruthy();
  stage("Verify");
  for (const name of ["Health", "Model ID", "Chat response"]) expect(screen.getByRole("heading", {name})).toBeTruthy();
  const response = screen.getByText("Response detail").closest("details")!;
  fireEvent.click(within(response).getByText("Response detail"));
  expect(JSON.parse(response.querySelector("pre")!.textContent!)).toEqual(run.simulation!.success!.response);
});

it("replays Configure from Inputs when opened directly and stays at the generated YAML", () => {
  vi.useFakeTimers();
  render(<OfflineWalkthrough run={catalogRuns[0]} documents={basicDocuments} selector={null} />);
  const tick = (ms: number) => act(() => vi.advanceTimersByTime(ms));
  stage("Configure");
  const configure = within(screen.getByRole("region", { name: "Configure" }));
  expect(configure.getByText(/Initial DeployPlan.*Helm values.*Kubernetes manifest/)).toBeTruthy();
  expect(configure.getByRole("status").textContent).toContain("Step 1 of 5. Inputs.");
  expect(configure.queryByLabelText("Generated YAML document")).toBeNull();
  for (let step = 2; step <= 5; step++) {
    tick(2000);
    expect(configure.getByRole("status").textContent).toContain("Step " + step + " of 5");
  }
  tick(4000);
  const yaml = within(configure.getByLabelText("Generated YAML document"));
  const inputs = within(configure.getByLabelText("Configuration inputs"));
  fireEvent.click(inputs.getByRole("button", { name: /Node.*dsrs-naboo-worker-a100-04/ }));
  expect(yaml.getByRole("button", { name: /nodeName.*dsrs-naboo-worker-a100-04/, pressed: true }).textContent)
    .toBe("dsrs-naboo-worker-a100-04");
  const output = within(configure.getByRole("group", { name: "Output document" }));
  fireEvent.click(output.getByRole("button", { name: "Manifest" }));
  expect(configure.getByLabelText("Rendered manifest document").textContent).toContain("kubernetes.io/hostname: dsrs-naboo-worker-a100-04");
  expect(configure.getByRole("button", { name: "Replay assembly" })).toBeTruthy();
  expect(screen.getByRole("region", { name: "Configure" }).textContent).not.toContain("offline-a100-node");
  fireEvent.click(output.getByRole("button", { name: "Values" }));
  fireEvent.click(configure.getByRole("button", { name: "Replay assembly" }));
  expect(configure.getByRole("status").textContent).toContain("Step 1 of 5");
  expect(configure.queryByLabelText("Generated YAML document")).toBeNull();
  stage("Approve");
  tick(4000);
  expect(screen.getByRole("region", { name: "Approve" })).toBeTruthy();
});

it("lets whole deployment playback wait for assembly and pause it at the current step", () => {
  vi.useFakeTimers();
  render(<OfflineWalkthrough run={catalogRuns[0]} documents={basicDocuments} selector={null} />);
  const tick = (ms: number) => act(() => vi.advanceTimersByTime(ms));
  const controls = within(screen.getByLabelText("Playback controls"));
  fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
  tick(1100);
  expect(screen.getByRole("region", { name: "Plan" })).toBeTruthy();
  tick(1100);
  const configure = within(screen.getByRole("region", { name: "Configure" }));
  expect(configure.getByRole("status").textContent).toContain("Step 1 of 5");
  tick(2000);
  fireEvent.click(controls.getByRole("button", { name: "Pause" }));
  tick(6000);
  expect(configure.getByRole("status").textContent).toContain("Step 2 of 5");
  fireEvent.click(controls.getByRole("button", { name: "Resume" }));
  for (let step = 3; step <= 5; step++) {
    tick(2000);
    expect(configure.getByRole("status").textContent).toContain("Step " + step + " of 5");
  }
  expect(configure.getByLabelText("Generated YAML document")).toBeTruthy();
  tick(2000);
  expect(screen.getByRole("region", { name: "Approve" })).toBeTruthy();
  tick(8000);
  const approval = within(screen.getByRole("region", { name: "Approve" }));
  expect(approval.getByText("Awaiting approval")).toBeTruthy();
  for (const name of ["Resume", "Next stage"]) {
    expect((controls.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
  }
  fireEvent.click(approval.getByRole("button", { name: "Approve" }));
  expect(screen.getByRole("region", { name: "Deploy" })).toBeTruthy();
  tick(1100);
  expect(screen.getByRole("region", { name: "Verify" })).toBeTruthy();
});

it("holds a declined replay at Approve and clears the choice on restart or run switch", () => {
  vi.useFakeTimers();
  render(<DeploymentWalkthrough />);
  const controls = within(screen.getByLabelText("Playback controls"));
  const approval = () => within(screen.getByRole("region", { name: "Approve" }));
  const decline = () => fireEvent.click(approval().getByRole("button", { name: "Decline" }));
  stage("Approve");
  decline();
  act(() => vi.advanceTimersByTime(8000));
  stage("Verify");
  expect(approval().getByText("Declined", {selector: "header > span"})).toBeTruthy();
  for (const name of ["Next stage", "Resume"]) expect((controls.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(controls.getByRole("button", { name: "Restart" }));
  stage("Approve");
  expect(approval().getByText("Awaiting approval")).toBeTruthy();
  decline();
  const tool = catalogRuns.find(run => run.id === "qwen25-tool")!;
  fireEvent.change(screen.getByRole("combobox", { name: "Run" }), { target: { value: tool.runId } });
  stage("Approve");
  expect(approval().getByText("Awaiting approval")).toBeTruthy();
  expect(approval().getByText("Accept automatic tool calls using the model’s native tool template.")).toBeTruthy();
  fireEvent.click(approval().getByRole("button", { name: "Approve" }));
  stage("Approve");
  expect(approval().getByText("Approved", { selector: "header > span" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
  stage("Approve");
  expect(approval().getByText("Awaiting approval")).toBeTruthy();
});

it("does not invent replica counts or mark missing endpoint evidence ready", () => {
  const run = structuredClone(catalogRuns[0]);
  const success = run.simulation!.success!;
  success.rollout = "Deployment successfully rolled out";
  success.checks = success.checks.filter(check => check.name !== "models");
  render(<OfflineWalkthrough run={run} selector={null} />);
  stage("Approve");
  fireEvent.click(within(screen.getByRole("region", { name: "Approve" })).getByRole("button", { name: "Approve" }));
  const deploy = within(screen.getByRole("region", { name: "Deploy" }));
  expect(deploy.getByText("Rollout complete")).toBeTruthy();
  expect(deploy.queryByText(/replicas ready/)).toBeNull();
  stage("Verify");
  const verify = within(screen.getByRole("region", { name: "Verify" }));
  expect(verify.getByText("Verification incomplete")).toBeTruthy();
  expect(verify.getByText("2 of 3 checks passed")).toBeTruthy();
  expect(verify.getByText("Not recorded")).toBeTruthy();
});
