// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { Component, EstimateResponse } from "../../lib/fitApi";
import { ResultSummary } from "./ResultPanel";

afterEach(cleanup);

const GIB = 2 ** 30;

function component(
  key: Component["key"],
  valueBytes: number | null,
  gaps: Component["gaps"] = [],
): Component {
  return {
    key,
    label: key === "kv_cache" ? "KV cache" : key.replace(/_/g, " "),
    value_bytes: valueBytes,
    state: valueBytes === null ? "unknown" : "estimated",
    source: valueBytes === null ? null : "test",
    coverage: [],
    gaps,
    overlap_risk: [],
  };
}

function response({
  modeled = 18 * GIB,
  available = 24 * GIB,
  relation = "within",
  partial = true,
  allAbsent = false,
}: {
  modeled?: number;
  available?: number;
  relation?: "within" | "exceeds";
  partial?: boolean;
  allAbsent?: boolean;
} = {}): EstimateResponse {
  const gap = { id: "kv_layout", label: "KV layout", class: "blocking" as const };
  const components = allAbsent
    ? [
        component("weights", null), component("kv_cache", null, [gap]),
        component("activation", null), component("cuda_graph", null),
        component("engine_cost", null),
      ]
    : [
        component("weights", modeled),
        component("kv_cache", partial ? null : 0, partial ? [gap] : []),
        component("activation", 0), component("cuda_graph", 0),
        component("engine_cost", 0),
      ];
  return {
    model: { model_id: "org/model", revision: "rev" },
    components,
    result: {
      modeled_total_bytes: modeled,
      completeness: partial ? "partial" : "complete",
    },
    budget: { relation, available_bytes: available },
    gaps: { blocking: partial ? [gap] : [], optional: [] },
    resolved_inputs: [],
    explanation: {
      weights: { candidate_bytes: 40 * GIB },
      kv_cache: { cache_groups: [] },
    },
  } as unknown as EstimateResponse;
}

function renderSummary(data: EstimateResponse, onShowCoverage = vi.fn()) {
  render(
    <ResultSummary
      data={data}
      stale={false}
      comparison={null}
      selected="weights"
      onSelect={vi.fn()}
      onShowCoverage={onShowCoverage}
      coverageOpen={false}
      coverageId="coverage-details"
    />,
  );
  return onShowCoverage;
}

describe("fit result summary", () => {
  it("shows a within-budget conclusion and coverage separately for a partial result", () => {
    const onShowCoverage = renderSummary(response());
    expect(screen.getByText("Fits within available VRAM")).toBeTruthy();
    expect(screen.getByText("18.00 GiB estimated · 24.00 GiB available")).toBeTruthy();
    expect(screen.getByText("Some memory is not included")).toBeTruthy();
    expect(screen.getByText("Affected: KV cache.")).toBeTruthy();
    const details = screen.getByRole("button", { name: "View details" });
    expect(details.getAttribute("aria-controls")).toBe("coverage-details");
    expect(details.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(details);
    expect(onShowCoverage).toHaveBeenCalledOnce();
    expect(screen.queryByText(/not a confirmed fit/i)).toBeNull();
    expect(screen.queryByText(/40 GiB/)).toBeNull();
  });

  it("shows the admitted recurrent guard and keeps the pool candidate outside the counted card", () => {
    const data = response();
    data.guard_annotations = [{ guard: "recurrent_state_unverified", status: "admitted_partial",
      message: "Mamba state page accounting is unverified.", location: null, detail: {} }];
    data.explanation.kv_cache.diagnostic_value_bytes = 992673792;
    data.explanation.kv_cache.not_modeled_detail = "whole-pool contribution depends on unverified per-request page count";
    renderSummary(data);
    expect(screen.getByText(/Mamba state page accounting is unverified/)).toBeTruthy();
    const card = screen.getByRole("button", { name: /KV cache.*Unknown.*Candidate excluded/ });
    expect(card.textContent).not.toContain("992,673,792");
    expect(screen.getByText("Candidate excluded").getAttribute("title")).toBe(data.explanation.kv_cache.not_modeled_detail);
  });

  it("shows the over-budget amount while retaining partial coverage", () => {
    renderSummary(response({ modeled: 28 * GIB, relation: "exceeds" }));
    expect(screen.getByText("Exceeds available VRAM")).toBeTruthy();
    expect(screen.getByText("28.00 GiB estimated · 24.00 GiB available")).toBeTruthy();
    expect(screen.getByText("4.00 GiB over budget")).toBeTruthy();
    expect(screen.getByText("Some memory is not included")).toBeTruthy();
  });

  it("omits the coverage notice for a complete estimate", () => {
    renderSummary(response({ partial: false }));
    expect(screen.getByText("Fits within available VRAM")).toBeTruthy();
    expect(screen.queryByText("Some memory is not included")).toBeNull();
  });

  it("keeps equality within budget", () => {
    renderSummary(response({ modeled: 24 * GIB, available: 24 * GIB }));
    expect(screen.getByText("Fits within available VRAM")).toBeTruthy();
    expect(screen.getByText("24.00 GiB estimated · 24.00 GiB available")).toBeTruthy();
  });

  it("does not classify an entirely unavailable estimate as Fit", () => {
    renderSummary(response({ modeled: 0, allAbsent: true }));
    expect(screen.getByText("Estimate unavailable")).toBeTruthy();
    expect(screen.getByText("No counted estimate is available · 24.00 GiB available")).toBeTruthy();
    expect(screen.queryByText("Fits within available VRAM")).toBeNull();
  });
});
