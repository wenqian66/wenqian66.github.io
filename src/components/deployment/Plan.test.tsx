// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import DeploymentWalkthrough from "../DeploymentWalkthrough";
import { catalogRuns } from "./OfflineWalkthrough";

afterEach(cleanup);

it("reopens the shared fleet and shows the selected recording's decisions for every catalog run", () => {
  render(<DeploymentWalkthrough />);
  const cases = [
    ["qwen25-expanded", "Use model dtype?", "bfloat16", 4, "17.92 GiB modeled", "3,759,013,888 B"],
    ["qwen25-fp16", "Requested dtype", "float16", 4, "17.92 GiB modeled", "3,759,013,888 B"],
    ["qwen25-tool", "Use model dtype?", "bfloat16", 4, "17.92 GiB modeled", "3,759,013,888 B"],
    ["qwen25-awq", "Quantization", "float16", 2, "3.14 GiB known subtotal", "940,441,600 B"],
    ["qwen3-basic", "Use model dtype?", "bfloat16", 16, "58.55 GiB modeled", "1,612,185,600 B"],
    ["qwen3-reasoning", "Use model dtype?", "bfloat16", 16, "58.55 GiB modeled", "1,612,185,600 B"],
    ["gptoss120b-mxfp4", "Quantization", "bfloat16", 15, "0.34 GiB known subtotal", "303,169,536 B"],
  ] as const;
  for (const [id, rule, dtype, fileCount, usage, kvBudget] of cases) {
    const run = catalogRuns.find(row => row.id === id)!;
    fireEvent.change(screen.getByRole("combobox", { name: "Model" }), { target: { value: run.request.model } });
    const picker = screen.queryByRole("combobox", { name: "Run" });
    if (picker) fireEvent.change(picker, { target: { value: run.runId } });
    fireEvent.click(within(screen.getByRole("list", { name: "Deployment stages" })).getByRole("button", { name: /Plan/ }));
    const plan = within(screen.getByRole("region", { name: "Plan" }));
    const select = (name: string) => fireEvent.click(plan.getByRole("tab", { name }));
    const panel = () => plan.getByRole("tabpanel");
    expect(plan.getByRole("tab", { selected: true }).textContent).toContain("Discover fleet");
    const rows = within(panel()).getAllByRole("row").slice(1);
    expect(rows.map(r => within(r).getByRole("rowheader").textContent)).toEqual(
      ["04", "03", "02", "01"].map(node => "dsrs-naboo-worker-a100-" + node));
    expect(rows.map(r => within(r).getAllByRole("cell").map(c => c.textContent))).toEqual(
      ["72", "3.8", "3.0", "1.1"].map(free => ["A100", "", free + " / 79.2 GiB"]));
    select("Resolve dtype");
    expect(panel().querySelector('[data-state="match"] strong')?.textContent).toBe(rule);
    expect(panel().querySelector(".plan-dtype-result strong")?.textContent).toBe(dtype);
    select("Engine candidates");
    expect(within(panel()).getAllByText("Retained")).toHaveLength(1);
    expect(within(panel()).getAllByText("Excluded")).toHaveLength(3);
    select("Weights & scheduler");
    expect(panel().textContent).toContain(fileCount + " SafeTensors files");
    select("Check placement");
    expect(panel().textContent).toContain(usage);
    expect(panel().textContent).toContain("72 GiB available");
    select("Initial DeployPlan");
    expect(panel().textContent).toContain("dsrs-naboo-worker-a100-04");
    expect(panel().textContent).not.toContain("offline-a100-node");
    expect(panel().textContent).toContain(kvBudget);
    expect(panel().textContent).toContain(run.model.revision);
  }
});
