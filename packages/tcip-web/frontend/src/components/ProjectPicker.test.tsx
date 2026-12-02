import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "@/api/client";
import { readRefusalText } from "@/api/http";
import {
  type OpenAnswer,
  type ProjectsListing,
  READ,
  type ReadProject,
  type SnapshotProject,
  UNREAD,
} from "@/api/types.generated";
import { LISTING_REFRESH_MS, ProjectPicker } from "@/components/ProjectPicker";
import { openKey, startOpen } from "@/lib/openProject";
import { useStore } from "@/store";
import { selectStanding } from "@/store/slices/notifications";
import { openedAs, PICKER, PROJECT_FIXTURES } from "@/test/projectRecords";
import { stateEnvelope, SUBJECT_SELECT_ANSWER } from "@/test/store";

type Selected = Awaited<ReturnType<typeof api.dataset.select>>;

vi.mock("@/api/client", () => {
  return {
    api: {
      projects: {
        list: vi.fn(),
        open: vi.fn(),
        remove: vi.fn(),
        rename: vi.fn(),
      },
      dataset: {
        select: vi.fn(),
      },
    },
  };
});

const { valley: VALLEY, ridge: RIDGE, empty: EMPTY, stray: STRAY } = PICKER;
const {
  picker: LISTING,
  picker_open: VALLEY_OPEN,
  picker_damaged: DAMAGED,
  picker_uncounted: UNCOUNTED,
  empty_listing: NO_PROJECTS,
} = PROJECT_FIXTURES;

/** The newest of Valley farm's dates holding labels. */
const [LANDED] = Object.entries(VALLEY.tree.subjects_by_date)
  .filter(([, subjects]) => subjects.length > 0)
  .map(([date]) => date)
  .reverse();

const SELECT_ANSWER = SUBJECT_SELECT_ANSWER;

// The backend already holds the project open, as it does when the person switches projects.
function backendHoldsValleyOpen() {
  vi.mocked(api.projects.list).mockResolvedValue(VALLEY_OPEN);
  vi.mocked(api.projects.open).mockResolvedValue(openedAs(VALLEY));
  vi.mocked(api.dataset.select).mockResolvedValue(SELECT_ANSWER);
}

/** The failed open standing for the listed project `p`, null when none does. */
const openFailure = (p: ReadProject) => selectStanding(openKey(p.record.id))(useStore.getState());

const initialStoreState = useStore.getState();

afterEach(cleanup);
beforeEach(() => {
  useStore.setState(initialStoreState, true);
  useStore.getState().setUser("grower");
  vi.mocked(api.projects.list).mockReset();
  vi.mocked(api.projects.open).mockReset();
  vi.mocked(api.projects.remove).mockReset();
  vi.mocked(api.projects.rename).mockReset();
  vi.mocked(api.dataset.select).mockReset();
});

describe("ProjectPicker", () => {
  it("lists each project by the display name its own record holds, with its stats", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    render(<ProjectPicker />);

    expect(await screen.findByText(VALLEY.record.display_name)).toBeInTheDocument();
    expect(screen.getAllByText(VALLEY.record.site).length).toBeGreaterThan(0);
    if (typeof VALLEY.image_count !== "number") {
      throw new Error("the produced listing left Valley farm's images uncounted");
    }
    expect(screen.getByText(`${VALLEY.image_count} image(s)`)).toBeInTheDocument();
    expect(screen.getByText(`${VALLEY.tree.captures.length} dates`)).toBeInTheDocument();
  });

  it("lists a directory whose record does not read by its path and the reason, with no open", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    render(<ProjectPicker />);

    if (STRAY.kind !== UNREAD) throw new Error("the produced stray's record read");
    expect(
      await screen.findByText(
        "the project record of /scratch/workspace/stray: " +
          "not a project yet: create it with initialize_project",
      ),
    ).toBeInTheDocument();
    expect(screen.getByText(STRAY.root)).toBeInTheDocument();
  });

  it("opens a project by its id, then selects a dataset inside its own directory", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    vi.mocked(api.projects.open).mockResolvedValue(openedAs(VALLEY));
    vi.mocked(api.dataset.select).mockResolvedValue(SELECT_ANSWER);
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    fireEvent.click(screen.getByRole("button", { name: "Open" }));

    await waitFor(() => expect(api.dataset.select).toHaveBeenCalledTimes(1));
    expect(api.projects.open).toHaveBeenCalledWith({
      id: VALLEY.record.id,
      user: "grower",
    });
    expect(vi.mocked(api.dataset.select).mock.calls[0][0]).toMatchObject({
      dataset_root: VALLEY.root,
      date: VALLEY.tree.captures.at(-1)!.name,
    });
    expect(useStore.getState().openProject).toEqual(openedAs(VALLEY).project);
  });

  it("rings the chosen date on the selected card's rail alone, though another card holds a capture of that name", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(RIDGE.record.display_name));
    const { date } = useStore.getState().openChoice;
    expect(VALLEY.tree.captures.map((capture) => capture.name)).toContain(date);

    const ringed = (project: typeof VALLEY) =>
      within(screen.getByRole("button", { name: project.record.display_name }))
        .getAllByTestId("season-tick")
        .filter((tick) => tick.className.includes("ring-2"));
    expect(ringed(RIDGE)).toHaveLength(1);
    expect(ringed(VALLEY)).toHaveLength(0);
  });

  it("lists a project created while the picker is on screen without a reload", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      vi.mocked(api.projects.list).mockResolvedValueOnce(NO_PROJECTS).mockResolvedValue(LISTING);
      render(<ProjectPicker />);
      expect(await screen.findByText("No projects.")).toBeInTheDocument();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(LISTING_REFRESH_MS);
      });

      expect(await screen.findByText(VALLEY.record.display_name)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  describe("a listing read in flight", () => {
    /** Show the first listing, then let the loop's second read start and stay pending. */
    async function withSecondReadPending() {
      const slow = Promise.withResolvers<ProjectsListing>();
      vi.mocked(api.projects.list)
        .mockResolvedValueOnce(LISTING)
        .mockReturnValueOnce(slow.promise)
        .mockResolvedValue(LISTING);
      render(<ProjectPicker />);
      fireEvent.click(await screen.findByText(VALLEY.record.display_name));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(LISTING_REFRESH_MS);
      });
      expect(api.projects.list).toHaveBeenCalledTimes(2);
      return slow;
    }

    beforeEach(() => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
    });
    afterEach(() => {
      vi.useRealTimers();
    });

    it("is not followed by another read until it answers and the interval passes again", async () => {
      const slow = await withSecondReadPending();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(2 * LISTING_REFRESH_MS);
      });
      expect(api.projects.list).toHaveBeenCalledTimes(2);

      await act(async () => {
        slow.resolve(LISTING);
        await vi.advanceTimersByTimeAsync(LISTING_REFRESH_MS);
      });
      expect(api.projects.list).toHaveBeenCalledTimes(3);
    });

    it("is joined by the refresh a rename asks for, which issues no read of its own", async () => {
      vi.mocked(api.projects.rename).mockResolvedValue(PROJECT_FIXTURES.renamed);
      useStore.setState({ user: "grower" });
      await withSecondReadPending();

      fireEvent.click(screen.getByText("Rename…"));
      fireEvent.change(screen.getByLabelText("New name"), {
        target: { value: PROJECT_FIXTURES.renamed.record.display_name },
      });
      fireEvent.click(screen.getByRole("button", { name: "Rename" }));
      await waitFor(() => expect(api.projects.rename).toHaveBeenCalledTimes(1));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0);
      });

      expect(api.projects.list).toHaveBeenCalledTimes(2);
    });
  });

  it("opens a project with no dated images and selects no dataset", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    vi.mocked(api.projects.open).mockResolvedValue(openedAs(EMPTY));
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(EMPTY.record.display_name));
    fireEvent.click(screen.getByRole("button", { name: "Open" }));

    await waitFor(() => expect(useStore.getState().openProject).toEqual(openedAs(EMPTY).project));
    expect(api.projects.open).toHaveBeenCalledWith({ id: EMPTY.record.id, user: "grower" });
    expect(api.dataset.select).not.toHaveBeenCalled();
  });

  it("refuses to open a project while the Annotator field holds no name, and says why at the field", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    useStore.getState().setUser("");
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    const field = screen.getByLabelText("Your name");
    fireEvent.change(field, { target: { value: "   " } });
    const open = screen.getByRole("button", { name: "Open" });
    expect(open).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("button", { name: "Rename…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Remove…" })).toBeDisabled();
    expect(field).toHaveAccessibleDescription(/Enter your name/);
    fireEvent.keyDown(field, { key: "Enter" });
    expect(useStore.getState().user).toBe("");
    fireEvent.click(open);
    expect(api.projects.open).not.toHaveBeenCalled();
  });

  it("says at a disabled Open why, reachable from the keyboard and shown beside it", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    useStore.getState().setUser("");
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    const open = screen.getByRole("button", { name: "Open" });
    const why = "Enter your name above to open a project.";
    expect(open).not.toBeDisabled();
    open.focus();
    expect(open).toHaveFocus();
    expect(open).toHaveAccessibleDescription(why);
    const shown = screen.getAllByText(why).filter((e) => !e.matches(".sr-only"));
    expect(shown).toHaveLength(1);
    expect(shown[0].parentElement).toContainElement(open);
  });

  it("keeps a typed name a draft until Enter commits it, and the open button then reads it", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    useStore.getState().setUser("");
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    const field = screen.getByLabelText("Your name");
    fireEvent.change(field, { target: { value: "j" } });
    expect(useStore.getState().user).toBe("");
    expect(screen.getByRole("button", { name: "Rename…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Open" })).not.toHaveAttribute("aria-disabled");

    fireEvent.keyDown(field, { key: "Enter" });
    expect(useStore.getState().user).toBe("j");
    expect(screen.getByRole("button", { name: "Rename…" })).toBeEnabled();
    expect(screen.queryByText(/Enter your name/)).not.toBeInTheDocument();
  });

  it("commits the typed name as typed and opens the project from the open button", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    vi.mocked(api.projects.open).mockResolvedValue(openedAs(VALLEY));
    vi.mocked(api.dataset.select).mockResolvedValue(SELECT_ANSWER);
    useStore.getState().setUser("");
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    fireEvent.change(screen.getByLabelText("Your name"), { target: { value: " jordan " } });
    fireEvent.click(screen.getByRole("button", { name: "Open" }));

    await waitFor(() =>
      expect(api.projects.open).toHaveBeenCalledWith({
        id: VALLEY.record.id,
        user: " jordan ",
      }),
    );
    expect(useStore.getState().user).toBe(" jordan ");
  });

  describe("an open in flight", () => {
    const VALLEY_OPENED = openedAs(VALLEY);
    const RIDGE_OPENED = openedAs(RIDGE);

    function pendingOpen() {
      const open = Promise.withResolvers<OpenAnswer>();
      vi.mocked(api.projects.list).mockResolvedValue(LISTING);
      vi.mocked(api.projects.open).mockReturnValue(open.promise);
      return open.reject;
    }

    /** Have the dataset select pending until the test resolves the promise returned. */
    function pendingSelect() {
      const select = Promise.withResolvers<Selected>();
      vi.mocked(api.dataset.select).mockReturnValue(select.promise);
      return select;
    }

    /** Merge the backend's snapshot naming `project` at `version`. */
    const merge = (project: SnapshotProject, version = 1) =>
      act(() => useStore.getState().mergeSnapshot(stateEnvelope({ version, project })));

    async function startOpeningValley() {
      render(<ProjectPicker />);
      fireEvent.click(await screen.findByText(VALLEY.record.display_name));
      fireEvent.click(screen.getByRole("button", { name: "Open" }));
      await waitFor(() => expect(useStore.getState().opening?.projectId).toBe(VALLEY.record.id));
    }

    it("records the failure for the project it was started for while that project is chosen", async () => {
      const reject = pendingOpen();
      await startOpeningValley();

      await act(() => Promise.resolve(reject(new Error("valley refused"))));

      expect(openFailure(VALLEY)?.context.project).toBe(VALLEY.record.id);
      expect(openFailure(VALLEY)?.sentence).toContain("valley refused");
      expect(await screen.findByText(/valley refused/)).toBeInTheDocument();
      expect(useStore.getState().opening).toBeNull();
    });

    it("drops the failure once another project has been chosen", async () => {
      const reject = pendingOpen();
      await startOpeningValley();
      fireEvent.click(screen.getByText(RIDGE.record.display_name));

      await act(() => Promise.resolve(reject(new Error("valley refused"))));

      expect(useStore.getState().notifications).toEqual([]);
      expect(screen.queryByText(/valley refused/)).not.toBeInTheDocument();
      expect(useStore.getState().opening).toBeNull();
    });

    it("drops the failure once a snapshot has adopted another project", async () => {
      const reject = pendingOpen();
      await startOpeningValley();
      merge(RIDGE_OPENED.project);

      await act(() => Promise.resolve(reject(new Error("valley refused"))));

      expect(useStore.getState().notifications).toEqual([]);
    });

    it("applies a success while the project is still the chosen one", async () => {
      pendingOpen();
      vi.mocked(api.projects.open).mockResolvedValue(VALLEY_OPENED);
      vi.mocked(api.dataset.select).mockResolvedValue(SELECT_ANSWER);
      await startOpeningValley();

      await waitFor(() => expect(useStore.getState().openProject).toEqual(VALLEY_OPENED.project));
    });

    it("drops a success once another project has been chosen", async () => {
      pendingOpen();
      vi.mocked(api.projects.open).mockResolvedValue(VALLEY_OPENED);
      const select = pendingSelect();
      await startOpeningValley();
      await waitFor(() => expect(api.dataset.select).toHaveBeenCalled());
      fireEvent.click(screen.getByText(RIDGE.record.display_name));

      await act(() => Promise.resolve(select.resolve(SELECT_ANSWER)));

      expect(useStore.getState().openProject).toBeNull();
      expect(useStore.getState().opening).toBeNull();
    });

    it("drops a success arriving after a newer snapshot adopted another project", async () => {
      pendingOpen();
      vi.mocked(api.projects.open).mockResolvedValue(VALLEY_OPENED);
      const select = pendingSelect();
      await startOpeningValley();
      await waitFor(() => expect(api.dataset.select).toHaveBeenCalled());
      merge(RIDGE_OPENED.project);

      await act(() => Promise.resolve(select.resolve(SELECT_ANSWER)));

      expect(useStore.getState().openProject).toEqual(RIDGE_OPENED.project);
    });

    it("drops a success once the project open before it has been adopted again", async () => {
      pendingOpen();
      vi.mocked(api.projects.open).mockResolvedValue(VALLEY_OPENED);
      const select = pendingSelect();
      const ridge = RIDGE_OPENED.project;
      useStore.setState({ openProject: ridge });
      await startOpeningValley();
      await waitFor(() => expect(api.dataset.select).toHaveBeenCalled());
      merge(VALLEY_OPENED.project, 1);
      merge(ridge, 2);

      await act(() => Promise.resolve(select.resolve(SELECT_ANSWER)));

      expect(useStore.getState().openProject).toEqual(ridge);
    });

    it("selects no dataset for an open whose project was superseded before it answered", async () => {
      vi.mocked(api.projects.list).mockResolvedValue(LISTING);
      const open = Promise.withResolvers<OpenAnswer>();
      vi.mocked(api.projects.open).mockReturnValue(open.promise);
      await startOpeningValley();
      merge(RIDGE_OPENED.project);

      await act(() => Promise.resolve(open.resolve(VALLEY_OPENED)));

      expect(api.dataset.select).not.toHaveBeenCalled();
    });

    it("keeps a held open when the store rejects a stale snapshot of another project", async () => {
      pendingOpen();
      vi.mocked(api.projects.open).mockResolvedValue(VALLEY_OPENED);
      const select = pendingSelect();
      merge(VALLEY_OPENED.project, 10);
      await startOpeningValley();
      await waitFor(() => expect(api.dataset.select).toHaveBeenCalled());
      merge(RIDGE_OPENED.project, 9);

      expect(useStore.getState().opening?.projectId).toBe(VALLEY.record.id);
      await act(() => Promise.resolve(select.resolve(SELECT_ANSWER)));

      expect(useStore.getState().opening).toBeNull();
      expect(useStore.getState().openProject).toEqual(VALLEY_OPENED.project);
      expect(useStore.getState().gui.dataset).toEqual(SELECT_ANSWER.selection);
    });

    it("preselects the listed open project under the replayed mount effect of StrictMode", async () => {
      backendHoldsValleyOpen();
      render(
        <StrictMode>
          <ProjectPicker />
        </StrictMode>,
      );

      await screen.findByText(VALLEY.record.display_name);
      await waitFor(() => expect(useStore.getState().openChoice.projectId).toBe(VALLEY.record.id));
      expect(api.projects.open).not.toHaveBeenCalled();
      expect(useStore.getState().opening).toBeNull();
    });

    it("leaves a newer request for the same project held when the obsolete one ends", async () => {
      vi.mocked(api.projects.list).mockResolvedValue(LISTING);
      const obsolete = Promise.withResolvers<OpenAnswer>();
      vi.mocked(api.projects.open)
        .mockReturnValueOnce(obsolete.promise)
        .mockReturnValueOnce(new Promise(() => {}));
      await startOpeningValley();
      const first = useStore.getState().opening?.requestId;
      fireEvent.click(screen.getByText(RIDGE.record.display_name));
      fireEvent.click(screen.getByText(VALLEY.record.display_name));
      fireEvent.click(screen.getByRole("button", { name: "Open" }));
      await waitFor(() => expect(api.projects.open).toHaveBeenCalledTimes(2));
      const second = useStore.getState().opening?.requestId;
      expect(second).not.toBe(first);

      await act(() => Promise.resolve(obsolete.reject(new Error("first refused"))));

      expect(useStore.getState().opening).toEqual({
        requestId: second,
        projectId: VALLEY.record.id,
      });
      expect(useStore.getState().notifications).toEqual([]);
    });

    it("leaves one request when a second open is started beside one in flight", async () => {
      pendingOpen();
      render(<ProjectPicker />);
      fireEvent.click(await screen.findByText(VALLEY.record.display_name));
      const [subject] = VALLEY.tree.subjects_by_date[LANDED];
      void startOpen(VALLEY, LANDED, subject, null);
      void startOpen(VALLEY, LANDED, subject, null);

      await waitFor(() => expect(api.projects.open).toHaveBeenCalled());
      expect(api.projects.open).toHaveBeenCalledTimes(1);
    });

    it("shows a failure only on the card of the project it belongs to", async () => {
      vi.mocked(api.projects.list).mockResolvedValue(LISTING);
      vi.mocked(api.projects.open)
        .mockRejectedValueOnce(new Error("valley refused"))
        .mockRejectedValueOnce(new Error("ridge refused"));
      render(<ProjectPicker />);
      await screen.findByText(RIDGE.record.display_name);
      const [{ name: ridgeDate }] = RIDGE.tree.captures;
      act(() =>
        useStore.getState().patchOpenChoice({ projectId: RIDGE.record.id, date: ridgeDate }),
      );
      await act(() => startOpen(VALLEY, null, null, null));

      expect(useStore.getState().notifications).toHaveLength(1);
      expect(screen.queryByText(/valley refused/)).not.toBeInTheDocument();

      await act(() => startOpen(RIDGE, ridgeDate, null, null));
      expect(within(screen.getByTestId("entry-in-place")).getByText(/ridge refused/)).toBeVisible();
    });

    it("dismissed on its card, moves focus to that card's Open button", async () => {
      vi.mocked(api.projects.list).mockResolvedValue(LISTING);
      vi.mocked(api.projects.open).mockRejectedValueOnce(new Error("valley refused"));
      render(<ProjectPicker />);
      fireEvent.click(await screen.findByText(VALLEY.record.display_name));
      await act(() => startOpen(VALLEY, null, null, null));

      const entry = screen.getByTestId("entry-in-place");
      fireEvent.click(within(entry).getByRole("button", { name: /^Dismiss: valley refused/ }));
      expect(screen.queryByTestId("entry-in-place")).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Open" })).toHaveFocus();
    });
  });

  it("marks the project the listing names as open", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(VALLEY_OPEN);
    render(<ProjectPicker />);

    await screen.findByText(RIDGE.record.display_name);
    expect(screen.getAllByText("open")).toHaveLength(1);
    expect(screen.getByText("open").closest(".tcip-panel")).toHaveTextContent(
      VALLEY.record.display_name,
    );
  });

  it("preselects the backend's open project and opens nothing until the person does", async () => {
    backendHoldsValleyOpen();
    render(<ProjectPicker />);

    await screen.findByText(VALLEY.record.display_name);
    await waitFor(() => expect(useStore.getState().openChoice.projectId).toBe(VALLEY.record.id));
    expect(api.projects.open).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Open" })).not.toHaveAttribute("aria-disabled");
  });

  it("lists the open project whose record will not read as an unread card and selects none", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(DAMAGED);
    render(<ProjectPicker />);

    const unread = DAMAGED.projects.find((p) => p.kind === UNREAD && p.root.endsWith("/valley"));
    if (unread?.kind !== UNREAD) throw new Error("the produced listing's valley record read");
    expect(await screen.findByText(unread.root)).toBeInTheDocument();
    expect(screen.getByText(readRefusalText(unread.problem))).toBeInTheDocument();
    await screen.findByText(RIDGE.record.display_name);
    await act(async () => {
      await Promise.resolve();
    });

    expect(DAMAGED.open_id).not.toBeNull();
    expect(useStore.getState().openChoice.projectId).toBeFalsy();
    expect(document.querySelectorAll('[aria-pressed="true"]')).toHaveLength(0);
  });

  it("states an uncounted project's problem on its card, which still opens", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(UNCOUNTED);
    render(<ProjectPicker />);

    const hill = UNCOUNTED.projects.find(
      (p) => p.kind === READ && p.record.display_name === "Hill block",
    );
    if (hill?.kind !== READ || typeof hill.image_count === "number") {
      throw new Error("the produced listing counted Hill block's images");
    }
    fireEvent.click(await screen.findByText(hill.record.display_name));

    expect(screen.getByText(hill.image_count.problem)).toBeInTheDocument();
    expect(screen.queryByText(/\[object Object\]/)).toBeNull();
    expect(screen.getByRole("button", { name: "Open" })).not.toHaveAttribute("aria-disabled");
  });

  it("keeps the project the person chose over the preselection", async () => {
    backendHoldsValleyOpen();
    useStore.getState().patchOpenChoice({ projectId: "other0000000" });
    render(<ProjectPicker />);

    await screen.findByText(VALLEY.record.display_name);
    expect(api.projects.open).not.toHaveBeenCalled();
    expect(useStore.getState().openChoice.projectId).toBe("other0000000");
  });

  it("removes a project by its id once its display name is typed", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    const { removed } = PROJECT_FIXTURES;
    vi.mocked(api.projects.remove).mockResolvedValue(removed);
    useStore.setState({ user: "grower" });
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    fireEvent.click(screen.getByText("Remove…"));
    const confirm = screen.getByRole("button", { name: "Remove" });
    expect(confirm).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Type the project name to confirm"), {
      target: { value: VALLEY.record.display_name },
    });
    fireEvent.click(confirm);

    await waitFor(() => expect(api.projects.remove).toHaveBeenCalledTimes(1));
    expect(api.projects.remove).toHaveBeenCalledWith({
      id: VALLEY.record.id,
      confirm_name: VALLEY.record.display_name,
      user: "grower",
    });
    await waitFor(() =>
      expect(useStore.getState().notifications.at(-1)).toMatchObject({
        kind: "notice",
        level: "info",
        sentence: `Removed ${VALLEY.record.display_name}. Archived as ${removed.archive_name}.`,
        context: { project: VALLEY.record.id },
      }),
    );
  });

  it("warns, naming the project, when the recent projects list was not updated behind a removal", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    vi.mocked(api.projects.remove).mockResolvedValue(PROJECT_FIXTURES.removed);
    localStorage.setItem("tcip.recent_projects", "{}");
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    fireEvent.click(screen.getByText("Remove…"));
    fireEvent.change(screen.getByLabelText("Type the project name to confirm"), {
      target: { value: VALLEY.record.display_name },
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));

    await waitFor(() => expect(useStore.getState().notifications).toHaveLength(2));
    localStorage.removeItem("tcip.recent_projects");
    expect(useStore.getState().notifications[0]).toMatchObject({
      kind: "notice",
      level: "warning",
      sentence:
        "Removed, but the recent projects list was not updated: " +
        "the recent-projects list in this browser does not hold project ids: {}",
      context: { project: VALLEY.record.id, target: VALLEY.record.display_name },
    });
  });

  it("renames a project's display name by its id, closing the dialog and raising no entry", async () => {
    vi.mocked(api.projects.list).mockResolvedValue(LISTING);
    const { renamed } = PROJECT_FIXTURES;
    vi.mocked(api.projects.rename).mockResolvedValue(renamed);
    useStore.setState({ user: "grower" });
    render(<ProjectPicker />);

    fireEvent.click(await screen.findByText(VALLEY.record.display_name));
    fireEvent.click(screen.getByText("Rename…"));
    fireEvent.change(screen.getByLabelText("New name"), {
      target: { value: renamed.record.display_name },
    });
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));

    await waitFor(() => expect(api.projects.rename).toHaveBeenCalledTimes(1));
    expect(api.projects.rename).toHaveBeenCalledWith({
      id: VALLEY.record.id,
      display_name: renamed.record.display_name,
      user: "grower",
    });
    await waitFor(() => expect(screen.queryByLabelText("New name")).not.toBeInTheDocument());
    expect(useStore.getState().notifications).toEqual([]);
  });
});
