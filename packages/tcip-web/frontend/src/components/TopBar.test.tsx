import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { NotificationsButton } from "@/components/Notifications";
import { TopBar } from "@/components/TopBar";
import { AGENT_NAME } from "@/lib/agentName";
import { NOTIFICATIONS, openPane, paneState, TERMINAL } from "@/lib/dock";
import { useStore } from "@/store";

const initialStoreState = useStore.getState();

beforeEach(() => {
  useStore.setState(initialStoreState, true);
  useStore.getState().resetDockLayout();
  useStore.getState().setUser("grower");
});

afterEach(cleanup);

/** The top bar as App renders it, its notifications button closed. */
function renderTopBar() {
  return render(
    <TopBar notifications={<NotificationsButton open={false} onToggle={() => {}} />} />,
  );
}

describe("TopBar logo", () => {
  it("shows the white side-stacked logo the dark bar calls for", () => {
    renderTopBar();
    const logos = screen.getAllByRole("img", { name: "Savanna Institute" });
    expect(logos).toHaveLength(1);
    expect(logos[0]).toHaveAttribute("src", "/assets/WHITE_SI_logo_SIDESTACKED.png");
  });
});

describe("TopBar before a name is committed", () => {
  it("shows the logo and the notifications button, and neither the tabs nor the agent toggle", () => {
    act(() => useStore.getState().setUser(""));
    renderTopBar();
    expect(screen.getByRole("img", { name: "Savanna Institute" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Notifications" })).toBeInTheDocument();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Toggle agent terminal" })).not.toBeInTheDocument();
  });
});

describe("TopBar agent button", () => {
  const agentButton = () => screen.getByRole("button", { name: "Toggle agent terminal" });

  it("shows a hidden icon and no word, its title the terminal header's own words", () => {
    renderTopBar();
    const button = agentButton();

    expect(button.textContent).not.toMatch(/[A-Za-z]/);
    expect(button.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
    expect(button).toHaveAttribute("title", AGENT_NAME);
    expect(screen.queryByTestId("handoff-mark")).not.toBeInTheDocument();
  });

  it("opens the terminal's pane, pressed while it is open, and minimizes it on a second press", () => {
    renderTopBar();
    expect(agentButton()).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(agentButton());
    expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("open");
    expect(agentButton()).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(agentButton());
    expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("minimized");
    expect(agentButton()).toHaveAttribute("aria-pressed", "false");
  });

  it("says the agent is writing its hand-off, with a mark, while the pane is not open and the switch waits", () => {
    renderTopBar();
    act(() => useStore.setState({ terminalPhase: "handing-off" }));
    expect(agentButton().title).toMatch(/writing its hand-off/);
    expect(screen.getByTestId("handoff-mark")).toBeInTheDocument();

    act(() => openPane(useStore.getState().dockModel, TERMINAL));
    expect(agentButton()).toHaveAttribute("title", AGENT_NAME);
    expect(screen.queryByTestId("handoff-mark")).not.toBeInTheDocument();
  });
});

describe("TopBar buttons on the right", () => {
  it("reads the agent toggle, the Panes menu, then the notifications button", () => {
    renderTopBar();
    const buttons = screen
      .getAllByRole("button")
      .filter((b) => b.getAttribute("role") !== "tab")
      .map((b) => b.getAttribute("aria-label"));
    expect(buttons).toEqual(["Toggle agent terminal", "Panes", "Notifications"]);
  });
});

describe("TopBar Panes menu", () => {
  /** Open the Panes menu from the keyboard, as a person tabbing to its button and pressing Enter. */
  function openMenu() {
    const button = screen.getByRole("button", { name: "Panes" });
    button.focus();
    fireEvent.click(button);
    return screen.getByRole("menu", { name: "Panes" });
  }

  const COMMANDS = [
    "Open agent terminal",
    "Minimize agent terminal",
    "Close agent terminal",
    "Open notifications",
    "Minimize notifications",
    "Close notifications",
    "Reset layout",
  ];

  it("reaches every command by its name from the keyboard, moving with the arrow keys", () => {
    renderTopBar();
    const menu = openMenu();
    const items = within(menu).getAllByRole("menuitem");
    expect(items.map((item) => item.getAttribute("aria-label"))).toEqual(COMMANDS);
    expect(items[0]).toHaveFocus();
    for (const item of items.slice(1)) {
      fireEvent.keyDown(document.activeElement!, { key: "ArrowDown" });
      expect(item).toHaveFocus();
    }
    fireEvent.keyDown(document.activeElement!, { key: "ArrowDown" });
    expect(items[0]).toHaveFocus();
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Panes" })).toHaveFocus();
  });

  it("keeps a command that cannot run focusable, disabled with its reason, which describes it", () => {
    renderTopBar();
    const menu = openMenu();
    const minimize = within(menu).getByRole("menuitem", { name: "Minimize agent terminal" });
    expect(minimize).toHaveAttribute("aria-disabled", "true");
    expect(minimize).toHaveAccessibleDescription("The agent terminal pane is closed.");
    fireEvent.click(minimize);
    expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("closed");
    expect(within(menu).getByRole("menuitem", { name: "Open agent terminal" })).not.toHaveAttribute(
      "aria-disabled",
    );
  });

  it("opens, minimizes and closes each pane, and Reset layout returns the default with both closed", () => {
    renderTopBar();
    const run = (name: string) =>
      fireEvent.click(within(openMenu()).getByRole("menuitem", { name }));
    const model = () => useStore.getState().dockModel;

    run("Open agent terminal");
    expect(paneState(model(), TERMINAL)).toBe("open");
    run("Open notifications");
    expect([paneState(model(), TERMINAL), paneState(model(), NOTIFICATIONS)]).toEqual([
      "minimized",
      "open",
    ]);
    run("Minimize notifications");
    expect(paneState(model(), NOTIFICATIONS)).toBe("minimized");
    run("Close agent terminal");
    expect(paneState(model(), TERMINAL)).toBe("closed");
    run("Open agent terminal");
    expect(paneState(model(), TERMINAL)).toBe("open");

    run("Reset layout");
    expect([paneState(model(), TERMINAL), paneState(model(), NOTIFICATIONS)]).toEqual([
      "closed",
      "closed",
    ]);
  });

  it("says the terminal starts once the person is named, before a name is committed", () => {
    act(() => useStore.getState().setUser(""));
    renderTopBar();
    const open = within(openMenu()).getByRole("menuitem", { name: "Open agent terminal" });
    expect(open).toHaveAttribute("aria-disabled", "true");
    expect(open).toHaveAccessibleDescription("The agent terminal starts once you enter your name.");
  });
});

describe("TopBar tab strip accessibility", () => {
  it("exposes the strip as a tablist and marks the active tab selected", () => {
    renderTopBar();
    const active = useStore.getState().gui.active_tab;
    const tablist = screen.getByRole("tablist");
    const tabs = screen.getAllByRole("tab");
    expect(tabs.length).toBeGreaterThan(1);
    expect(tablist).toContainElement(tabs[0]);
    const selected = tabs.filter((t) => t.getAttribute("aria-selected") === "true");
    expect(selected).toHaveLength(1);
    expect(selected[0]).toHaveTextContent(new RegExp(active, "i"));
  });

  it("moves aria-selected to the clicked tab", () => {
    renderTopBar();
    const inferenceTab = screen.getByRole("tab", { name: /inference/i });
    fireEvent.click(inferenceTab);
    expect(inferenceTab).toHaveAttribute("aria-selected", "true");
  });

  it("points each tab's aria-controls at that tab's own panel id", () => {
    renderTopBar();
    const inferenceTab = screen.getByRole("tab", { name: /inference/i });
    expect(inferenceTab).toHaveAttribute("id", "tab-inference");
    expect(inferenceTab).toHaveAttribute("aria-controls", "tabpanel-inference");
  });

  it("keeps only the active tab in the Tab order, a roving tabindex", () => {
    renderTopBar();
    const tabs = screen.getAllByRole("tab");
    const active = tabs.filter((t) => t.getAttribute("aria-selected") === "true");
    const inactive = tabs.filter((t) => t.getAttribute("aria-selected") !== "true");
    expect(active).toHaveLength(1);
    expect(active[0]).toHaveAttribute("tabindex", "0");
    inactive.forEach((t) => expect(t).toHaveAttribute("tabindex", "-1"));

    fireEvent.click(screen.getByRole("tab", { name: /inference/i }));
    expect(screen.getByRole("tab", { name: /inference/i })).toHaveAttribute("tabindex", "0");
    expect(screen.getByRole("tab", { name: /training/i })).toHaveAttribute("tabindex", "-1");
  });

  it("moves selection and focus with the arrow keys, wrapping at either end", () => {
    renderTopBar();
    const training = screen.getByRole("tab", { name: /training/i });
    fireEvent.click(training);
    training.focus();

    fireEvent.keyDown(training, { key: "ArrowRight" });
    const inference = screen.getByRole("tab", { name: /inference/i });
    expect(inference).toHaveAttribute("aria-selected", "true");
    expect(inference).toHaveFocus();

    fireEvent.keyDown(inference, { key: "ArrowLeft" });
    expect(screen.getByRole("tab", { name: /training/i })).toHaveAttribute("aria-selected", "true");

    const first = screen.getAllByRole("tab")[0];
    fireEvent.click(first);
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowLeft" });
    const last = screen.getAllByRole("tab").at(-1) as HTMLElement;
    expect(last).toHaveAttribute("aria-selected", "true");
  });
});
