import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Dock } from "@/components/Dock";
import { defaultDockModel, NOTIFICATIONS, openPane, resetDockModel } from "@/lib/dock";
import { dockWithNotificationsOpen, measureWindow, PANE_FOCUS } from "@/test/dock";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Dock with the notifications pane open", () => {
  beforeEach(measureWindow);

  // jsdom computes no stacking: a modal painting above the open pane is read in a browser.
  it("holds the layout and its pane beside the work area in one isolated stacking layer", async () => {
    const { container } = render(dockWithNotificationsOpen());
    const pane = await PANE_FOCUS.panel();

    const dock = container.firstElementChild as HTMLElement;
    expect(dock).toHaveClass("isolate");
    expect(dock).toContainElement(pane);
  });

  it("bounds the pane's splitter from the dock's measured width", async () => {
    render(dockWithNotificationsOpen());
    await PANE_FOCUS.panel();
    const splitter = screen.getByRole("separator");
    expect(splitter).toHaveAttribute("aria-valuemin", "320");
    expect(splitter).toHaveAttribute("aria-valuemax", "896");
  });

  it("keeps the work area's element through a reset of the arrangement", async () => {
    const model = defaultDockModel();
    openPane(model, NOTIFICATIONS);
    const work = <p>the work in hand</p>;
    const { rerender } = render(<Dock model={model} work={work} />);
    const before = await screen.findByText("the work in hand");
    rerender(<Dock model={resetDockModel(model)} work={work} />);
    expect(screen.getByText("the work in hand")).toBe(before);
    expect(screen.queryByRole("tabpanel", { name: "Notifications" })).not.toBeInTheDocument();
  });
});
