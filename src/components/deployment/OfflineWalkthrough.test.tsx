// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import DeploymentWalkthrough from "../DeploymentWalkthrough";
import records from "../../data/offlineWalkthrough/runs.json";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});
function choose(id: string) {
  fireEvent.change(screen.getByRole("combobox", { name: "Scenario" }), { target: { value: id } });
}
function stage(name: string) {
  const nav = within(screen.getByRole("list", { name: "Deployment stages" }));
  fireEvent.click(nav.getByRole("button", { name: new RegExp(name) }));
}

it("selects independent runs, preserves the pinned revision, and compares recorded values", () => {
  render(<DeploymentWalkthrough />);
  for (const run of records.runs) {
    choose(run.id);
    expect(screen.getByText(run.request.raw_request, { selector: "blockquote" })).toBeTruthy();
    expect(screen.getAllByText(run.model.revision).length).toBeGreaterThan(0);
  }
  choose("qwen25-expanded");
  fireEvent.click(screen.getByText("Compare Qwen2.5 baseline and expanded"));
  const row = screen.getByText("kv_cache_bytes", { selector: "code" }).closest("tr")!;
  const getKV = (i: number) => records.runs[i].estimates.at(-1)!.memory.kv_cache_bytes;
  expect(row.textContent).toContain(String(getKV(0)));
  expect(row.textContent).toContain(String(getKV(1)));
  fireEvent.click(screen.getByLabelText("Include unchanged fields"));
  expect(screen.getByText("weight_bytes", { selector: "code" }).closest("tr")!.textContent).toContain("Equal");
});

it("traces Base to its exact YAML token and chart-owned flags to the rendered command", async () => {
  render(<DeploymentWalkthrough />);
  choose("qwen25-awq"); stage("Configure");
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

it("keeps the evidence block and downstream execution states during playback and keyboard navigation", async () => {
  render(<DeploymentWalkthrough />);
  const selector = screen.getByRole("combobox", { name: "Scenario" });
  selector.focus();
  await userEvent.selectOptions(selector, "qwen3-reasoning");
  const nav = screen.getByRole("list", { name: "Deployment stages" });
  expect(document.activeElement).toBe(screen.getByRole("combobox", { name: "Scenario" }));
  const before = nav.textContent;
  fireEvent.click(screen.getByRole("button", { name: "Replay planning run" }));
  expect(nav.textContent).toBe(before);
  stage("Configure");
  expect(screen.getAllByText(/Missing pinned README.md/).length).toBeGreaterThan(0);
  expect(screen.queryByLabelText("Generated YAML document")).toBeNull();
  const target = within(nav).getByRole("button", { name: /Verify/ });
  target.focus(); await userEvent.keyboard("{Enter}");
  expect(screen.getByRole("heading", { name: "Verify" })).toBeTruthy();
  expect(screen.getByText("Not reached. The run stopped at Configure.")).toBeTruthy();
  expect(nav.textContent).toBe(before);
  choose("gptoss120b-mxfp4"); stage("Verify");
  expect(screen.getByText("Runtime verification · Not executed.")).toBeTruthy();
  stage("Approve");
  await waitFor(() => expect(screen.getByText("Deployment approval · Not requested.")).toBeTruthy());
});

it("traces both required automatic-choice settings from checked proposals to the two generated documents", async () => {
  render(<DeploymentWalkthrough />);
  choose("apply-01/qwen25-auto-tool-choice");
  expect(screen.getByText("Simulated deployment walkthrough")).toBeTruthy();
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
  fireEvent.click(screen.getByRole("button", { name: "Replay simulation" }));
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
  choose("qwen3-reasoning"); stage("Configure");
  expect(screen.getAllByText(/Missing pinned README.md/).length).toBeGreaterThan(0);
  expect(screen.queryByLabelText("Generated YAML document")).toBeNull();
});
