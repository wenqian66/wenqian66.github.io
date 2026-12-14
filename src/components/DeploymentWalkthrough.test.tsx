// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import DeploymentWalkthrough from "./DeploymentWalkthrough";
import { recordedScenario, type RecordedScenario } from "../data/recordedDeployment";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

beforeEach(() => {
  (globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  });
});

function renderWalkthrough(scenario: RecordedScenario = recordedScenario) {
  return render(<DeploymentWalkthrough scenario={scenario} />);
}

async function advanceToApproval() {
  fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
  for (let index = 0; index < 4; index += 1) {
    await act(async () => vi.advanceTimersByTime(900));
  }
}

describe("recorded deployment page structure", () => {
  it("shows the human request, keeps the command in a closed disclosure, and preserves the calculator link", () => {
    renderWalkthrough();
    expect(screen.getByText(recordedScenario.request)).toBeTruthy();
    const disclosure = screen.getByText("Reproduce this run").closest("details")!;
    expect(disclosure.open).toBe(false);
    expect(within(disclosure).getByText(/PYTHONPATH=. python -m agent apply/)).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /Open Fit Calculator|Open full calculation/ }).length).toBeGreaterThan(0);
    expect(screen.queryByText("Resolve the model")).toBeNull();
  });

  it("renders one connected six-stage pipeline in execution order", () => {
    renderWalkthrough();
    const pipeline = screen.getByRole("list", { name: "Deployment stages" });
    expect(within(pipeline).getAllByRole("button").map((button) => button.textContent)).toEqual([
      "1RequestActive", "2PlanPending", "3ConfigurePending", "4ApprovePending", "5DeployPending", "6VerifyPending",
    ]);
  });
});

describe("request and planning evidence", () => {
  it("distinguishes the LLM draft from deterministic verification and shows verified provenance", () => {
    renderWalkthrough();
    const flow = screen.getByLabelText("Request verification flow");
    expect(within(flow).getAllByText("LLM draft").length).toBe(2);
    expect(within(flow).getByText("Deterministic verifier")).toBeTruthy();
    expect(screen.getAllByText("Deterministically verified").length).toBeGreaterThan(0);
    expect(screen.getByText(/Draft only. It is not authoritative/)).toBeTruthy();
  });

  it("routes CLI flags to their verified consumers", () => {
    renderWalkthrough();
    expect(screen.getByText("apply", { selector: "code" }).parentElement?.textContent).toContain("deployment and runtime verification");
    expect(screen.getByText("--kube-context", { selector: "code" }).parentElement?.textContent).toContain("Fleet discovery");
    expect(screen.getByText("--release-name", { selector: "code" }).parentElement?.textContent).toContain("Configuration generation");
    expect(screen.getByText("--image", { selector: "code" }).parentElement?.textContent).toContain("memory rules");
  });

  it("shows model, runtime, and fleet groups without inventing a benchmark or unknown memory", () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: /2Plan/ }));
    expect(screen.getByText("Model identity")).toBeTruthy();
    expect(screen.getByText("Runtime identity")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Fleet evidence" })).toBeTruthy();
    expect(screen.getByText("vLLM selected from explicit user choice")).toBeTruthy();
    expect(screen.queryByText(/benchmark selected vLLM/i)).toBeNull();
    expect(screen.getAllByText("Unknown").length).toBe(3);
    expect(screen.getByText("14.185 GiB")).toBeTruthy();
    expect(screen.getByText("3.5 GiB")).toBeTruthy();
  });
});

describe("configuration artifacts", () => {
  it("selects an argument and reveals source, validation, and resource impact", async () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: /3Configure/ }));
    await userEvent.click(screen.getByRole("tab", { name: "Recorded arguments" }));
    await userEvent.click(screen.getByRole("button", { name: /--revision/ }));
    const selected = screen.getByText("Selected argument").parentElement!;
    expect(selected.textContent).toContain("a09a35458c702b33eeacc393d103063234e8bc28");
    expect(selected.textContent).toContain("Plan derived");
    expect(selected.textContent).toContain("Pinned identity observed");
    expect(selected.textContent).toContain("No");
  });

  it("shows only retained launch arguments and honest unavailable artifact tabs", async () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: /3Configure/ }));
    await userEvent.click(screen.getByRole("tab", { name: "Recorded arguments" }));
    expect(screen.getByText("Observed in the startup log")).toBeTruthy();
    await userEvent.click(screen.getByRole("tab", { name: "Generated values" }));
    expect(screen.getByRole("tabpanel", { name: "Generated values" }).textContent).toContain("Generated values was not retained");
    expect(screen.getByText(/Capacity recheck status is also unavailable/)).toBeTruthy();
  });
});

describe("approval and deterministic playback", () => {
  it("pauses at approval and continues locally without a network request", async () => {
    vi.useFakeTimers();
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    renderWalkthrough();
    await advanceToApproval();
    expect(screen.getByText("Playback: Waiting for recorded approval")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Approve" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Continue recorded approval" }));
    expect(screen.getByRole("heading", { name: "Deploy" })).toBeTruthy();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("a denied fixture terminates and cannot continue to Deploy", async () => {
    vi.useFakeTimers();
    const denied: RecordedScenario = {
      ...recordedScenario,
      finalState: "DENIED",
      approval: { result: "denied", payload: null },
      stages: recordedScenario.stages.map((stage) => stage.id === "approve" ? { ...stage, state: "Failed" } : stage),
    };
    renderWalkthrough(denied);
    await advanceToApproval();
    expect(screen.getByText("Playback: Failed")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Continue recorded approval" })).toBeNull();
    expect(screen.getByText(/terminates at denial/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /5Deploy/ }).textContent).toContain("Pending");
  });

  it("supports pause, resume, previous, next, direct selection, and restart", () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    expect(screen.getByText("Playback: Paused")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Resume" }));
    expect(screen.getByText("Playback: Playing")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /3Configure/ }));
    expect(screen.getByRole("heading", { name: "Configure" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Previous stage" }));
    expect(screen.getByRole("heading", { name: "Plan" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Next stage" }));
    expect(screen.getByRole("heading", { name: "Configure" })).toBeTruthy();
    fireEvent.click(within(screen.getByLabelText("Playback controls")).getByRole("button", { name: "Restart" }));
    expect(screen.getByText("Playback: Idle")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Request" })).toBeTruthy();
  }, 10_000);

  it("uses zero-delay state updates when reduced motion is requested", async () => {
    vi.useFakeTimers();
    vi.mocked(window.matchMedia).mockReturnValue({ matches: true, media: "", addEventListener: vi.fn(), removeEventListener: vi.fn() } as unknown as MediaQueryList);
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: "Replay deployment" }));
    for (let index = 0; index < 4; index += 1) {
      await act(async () => vi.advanceTimersByTime(0));
    }
    expect(document.querySelector("[data-reduced-motion='true']")).toBeTruthy();
    expect(screen.getByText("Playback: Waiting for recorded approval")).toBeTruthy();
  });
});

describe("recorded deployment and verification boundaries", () => {
  it("renders events in recorded order and does not fabricate Kubernetes events", () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: /5Deploy/ }));
    const labels = ["Runtime process started", "Model loading started", "Model loading completed", "KV cache allocated", "Server startup completed", "Startup health probe returned"];
    const positions = labels.map((label) => document.body.textContent!.indexOf(label));
    expect([...positions].sort((a, b) => a - b)).toEqual(positions);
    expect(screen.queryByText("Pod scheduled")).toBeNull();
    expect(screen.queryByText("Helm release installed")).toBeNull();
    expect(screen.getByText(/Runtime startup is observed, but the deployment stage cannot be marked passed/)).toBeTruthy();
  });

  it("keeps all run_eval checks independent and gates READY", () => {
    renderWalkthrough();
    fireEvent.click(screen.getByRole("button", { name: /6Verify/ }));
    for (const name of ["Health", "Model ID", "Response"]) {
      const card = screen.getByRole("heading", { name }).parentElement!.parentElement!;
      expect(card.textContent).toContain("Unavailable");
      expect(card.textContent).toContain("Not present in run_eval recording");
    }
    expect(screen.getAllByText("Recording incomplete").length).toBeGreaterThan(0);
    expect(screen.queryByText("READY")).toBeNull();
    expect(screen.getByText("predictions.jsonl line 25")).toBeTruthy();
  });
});
