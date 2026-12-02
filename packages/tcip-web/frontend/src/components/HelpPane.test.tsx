import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Dock } from "@/components/Dock";
import { useHelpKey } from "@/hooks/useHelpKey";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import { HELP, paneState } from "@/lib/dock";
import { useStore } from "@/store";
import { closeEveryPane, measureWindow } from "@/test/dock";

/** The dock over the store's arrangement, with `?` bound as the shell binds it and a text field
 *  in the work area. */
function Page() {
  useHelpKey();
  const model = useStore((s) => s.dockModel);
  return <Dock model={model} work={<input aria-label="Field" />} />;
}

const help = () => screen.queryByRole("region", { name: "Help" });

beforeEach(() => {
  measureWindow();
  closeEveryPane();
  act(() => useStore.getState().setActiveTab("annotate"));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("the Help pane", () => {
  it("opens docked on '?', its heading taking the keyboard, stays on Escape, and closes from its header", async () => {
    render(<Page />);
    expect(help()).not.toBeInTheDocument();

    fireEvent.keyDown(document.body, { key: "?" });
    expect(await screen.findByRole("region", { name: "Help" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    const heading = screen.getByRole("heading", { name: "Help" });
    await waitFor(() => expect(heading).toHaveFocus());

    fireEvent.keyDown(heading, { key: "Escape" });
    expect(help()).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Close help" }));
    expect(paneState(useStore.getState().dockModel, HELP)).toBe("closed");
    expect(help()).not.toBeInTheDocument();
  });

  it("ignores '?' typed into a focused form control", async () => {
    render(<Page />);
    const field = await screen.findByRole("textbox", { name: "Field" });
    fireEvent.keyDown(field, { key: "?" });
    expect(help()).not.toBeInTheDocument();

    fireEvent.keyDown(document.body, { key: "?" });
    expect(await screen.findByRole("region", { name: "Help" })).toBeInTheDocument();
  });

  it("lists every Annotate binding from the one declaration the tab binds, on the Annotate tab", async () => {
    render(<Page />);
    act(() => useStore.getState().showPane(HELP));
    await screen.findByRole("region", { name: "Help" });

    for (const binding of Object.values(ANNOTATE_KEYS)) {
      expect(screen.getByText(binding.desc)).toBeInTheDocument();
    }
    for (const key of ["0–9", "Double-click", "Right-click"]) {
      expect(screen.getByText(key)).toBeInTheDocument();
    }
  });

  it("lists only the keys every tab has on another tab", async () => {
    act(() => useStore.getState().setActiveTab("meta"));
    render(<Page />);
    act(() => useStore.getState().showPane(HELP));
    await screen.findByRole("region", { name: "Help" });

    expect(screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent)).toEqual([
      "Global",
    ]);
    expect(screen.queryByText(ANNOTATE_KEYS.accept.desc)).not.toBeInTheDocument();
  });
});
