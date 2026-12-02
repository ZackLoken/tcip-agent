import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { CONF_ADMITTED, type ServedFlag } from "@/api/types.generated";
import { ReviewStrip } from "@/components/annotate/ReviewStrip";
import { itemName, type AnnotationItem, type ReviewItem } from "@/lib/reviewItems";
import { ANNOTATE_ANSWERS } from "@/test/annotate";
import { RESULTS_ANSWERS } from "@/test/deliveryRecords";
import { LABEL_ANSWERS, servedFlag, servedProposal } from "@/test/labels";

afterEach(cleanup);

const BUCKET = ANNOTATE_ANSWERS.buckets.review;
const SOURCES = [
  { bucket: BUCKET, name: "sam, Jan 1, 12:00 AM" },
  { bucket: ANNOTATE_ANSWERS.buckets.single, name: "detector, Jan 1, 12:00 AM" },
];

const focusedProposal: ReviewItem = {
  kind: "proposal",
  proposal: {
    ...servedProposal({ subject: "fruit", bbox: [0, 0, 10, 10], score: 0.9, index: 3 }),
    bucket: BUCKET,
  },
  shape: "box",
  bbox: [0, 0, 10, 10],
  match: "proposal_only",
  at: [5, 5],
  flags: [],
};

const focusedBox: AnnotationItem = {
  kind: "annotation",
  shape: "box",
  ref: 0,
  annotation: { subject: "fruit", attributes: {}, iscrowd: false },
  bbox: [0, 0, 10, 10],
  match: "annotation_only",
  at: [5, 5],
  flags: [],
};

const openFlag: ServedFlag = servedFlag({
  text: "fruit or gall?",
  target: { bucket: BUCKET, index: 3 },
});

function renderStrip(over: Partial<Parameters<typeof ReviewStrip>[0]> = {}) {
  const handlers = {
    onSource: vi.fn(),
    onFilters: vi.fn(),
    onScope: vi.fn(),
    onStep: vi.fn(),
    onJump: vi.fn(),
    onAccept: vi.fn(),
    onAcceptAll: vi.fn(),
    onEdit: vi.fn(),
    onReject: vi.fn(),
    onFlagsOpen: vi.fn(),
    onFlag: vi.fn(),
    onResolve: vi.fn(),
  };
  render(
    <ReviewStrip
      sources={SOURCES}
      source={BUCKET}
      reviewing
      scored
      sourceEmpty={false}
      operatingPoint={RESULTS_ANSWERS.admitted_operating_point}
      filters={{ confidence: 0.42, match: "all" }}
      scope="all"
      canAccept
      canReject
      flagRefusal={null}
      acceptAllCount={0}
      scopeCounts={{ all: 7, unreviewed: 3, flagged: 0 }}
      flagCount={0}
      focused={focusedProposal}
      position={2}
      total={7}
      flags={[]}
      flagsOpen={false}
      {...handlers}
      {...over}
    />,
  );
  return handlers;
}

describe("ReviewStrip", () => {
  it("names the focused item for the stepper", () => {
    expect(itemName(focusedProposal)).toBe("fruit proposal 0.90");
    expect(itemName(focusedBox)).toBe("fruit box");
    expect(itemName(null)).toBeNull();
  });

  it("carries the filters and the scope to the tab", () => {
    const h = renderStrip();
    fireEvent.change(screen.getByRole("spinbutton", { name: "Confidence floor" }), {
      target: { value: "0.6" },
    });
    expect(h.onFilters).toHaveBeenCalledWith({ confidence: 0.6, match: "all" });
    fireEvent.change(screen.getByRole("combobox", { name: "Show" }), {
      target: { value: "proposal_only" },
    });
    expect(h.onFilters).toHaveBeenCalledWith({ confidence: 0.42, match: "proposal_only" });
    fireEvent.change(screen.getByRole("combobox", { name: "Review" }), {
      target: { value: "flagged" },
    });
    expect(h.onScope).toHaveBeenCalledWith("flagged");
  });

  it("offers the three match types by their plain names and no geometry filter", () => {
    renderStrip();
    const options = screen.getByRole("combobox", { name: "Show" }).querySelectorAll("option");
    expect(Array.from(options, (o) => o.textContent)).toEqual([
      "all",
      "Matched",
      "Proposed",
      "Labeled",
    ]);
    expect(screen.queryByRole("combobox", { name: "Item type" })).not.toBeInTheDocument();
  });

  it("labels the scope it steps through Review, its accessible name the same word", () => {
    renderStrip();
    const scope = screen.getByRole("combobox", { name: "Review" });
    expect(scope.closest("label")?.firstChild?.textContent?.trim()).toBe("Review");
  });

  it("names each scope with its count and shows the position in the review path", () => {
    renderStrip();
    const options = screen.getByRole("combobox", { name: "Review" }).querySelectorAll("option");
    expect(Array.from(options, (o) => o.textContent)).toEqual([
      "all (7)",
      "unreviewed (3)",
      "flagged (0)",
    ]);
    expect(screen.queryByText(/items/)).not.toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Item position" })).toHaveValue("2");
    expect(screen.getByText("/ 7")).toBeInTheDocument();
  });

  it("accept, edit and reject reach the tab, each naming its key", () => {
    const h = renderStrip();
    fireEvent.click(screen.getByRole("button", { name: "Accept" }));
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.click(screen.getByRole("button", { name: "Reject" }));
    expect(h.onAccept).toHaveBeenCalledTimes(1);
    expect(h.onEdit).toHaveBeenCalledTimes(1);
    expect(h.onReject).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Accept" })).toHaveAttribute(
      "title",
      expect.stringMatching(/\(a\)$/),
    );
  });

  it("accept and reject are each enabled by their own target, a disabled one saying why", () => {
    renderStrip({ canAccept: true, canReject: false });
    expect(screen.getByRole("button", { name: "Accept" })).not.toHaveAttribute("aria-disabled");
    expect(screen.getByRole("button", { name: "Reject" })).toHaveAccessibleDescription(
      "Nothing on this image waits to be rejected",
    );
    cleanup();
    const h = renderStrip({ canAccept: false, canReject: true });
    const accept = screen.getByRole("button", { name: "Accept" });
    expect(accept).toHaveAttribute("aria-disabled", "true");
    expect(accept).toHaveAccessibleDescription("Nothing on this image waits to be accepted");
    fireEvent.click(accept);
    expect(h.onAccept).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Reject" })).not.toHaveAttribute("aria-disabled");
  });

  it("offers Edit for a focused proposal only", () => {
    renderStrip({ focused: focusedBox });
    expect(screen.getByRole("button", { name: "Edit" })).toHaveAccessibleDescription(
      "Select a proposal to edit it",
    );
  });

  it("decides in the order Flag, Accept all, Accept, Edit and Reject while a source is drawn", () => {
    renderStrip({ acceptAllCount: 2 });
    const decide = screen.getByRole("group", { name: "Decide" });
    expect(Array.from(decide.querySelectorAll("button"), (b) => b.textContent)).toEqual([
      "Flag",
      "Accept all (2)",
      "Accept",
      "Edit",
      "Reject",
    ]);
  });

  it("chooses the review source by its name, or none", () => {
    const h = renderStrip();
    const source = screen.getByRole("combobox", { name: "Review source" });
    expect(source).toHaveValue(BUCKET);
    expect(Array.from(source.querySelectorAll("option"), (o) => o.textContent)).toEqual([
      "None",
      ...SOURCES.map((s) => s.name),
    ]);
    fireEvent.change(source, { target: { value: SOURCES[1].bucket } });
    expect(h.onSource).toHaveBeenLastCalledWith(SOURCES[1].bucket);
    fireEvent.change(source, { target: { value: "" } });
    expect(h.onSource).toHaveBeenLastCalledWith(null);
  });

  it("says the source holds nothing on this image, and offers no confidence for proposals without scores", () => {
    renderStrip({ sourceEmpty: true, reviewing: false });
    expect(screen.getByText("Nothing on this image")).toBeInTheDocument();
    cleanup();
    renderStrip({ scored: false });
    expect(screen.queryByRole("spinbutton", { name: "Confidence floor" })).toBeNull();
    expect(screen.getByRole("combobox", { name: "Show" })).toBeInTheDocument();
  });

  it("with nothing served the filters, Accept all and Edit are absent and the stepper still works", () => {
    const h = renderStrip({
      source: null,
      reviewing: false,
      operatingPoint: null,
      canAccept: false,
      canReject: false,
    });
    expect(screen.queryByRole("spinbutton", { name: "Confidence floor" })).toBeNull();
    expect(screen.queryByRole("combobox", { name: "Show" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Accept all/ })).toBeNull();
    expect(screen.queryByRole("button", { name: "Edit" })).toBeNull();
    expect(screen.getByRole("button", { name: "Accept" })).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(screen.getByRole("button", { name: "Next item" }));
    expect(h.onStep).toHaveBeenCalledWith(1);
  });

  it("names the operating point the bucket's assessment admits", () => {
    const admitted = RESULTS_ANSWERS.admitted_operating_point;
    if (admitted.kind !== CONF_ADMITTED) throw new Error("the produced bucket admits no conf");
    renderStrip();
    expect(
      screen.getByRole("spinbutton", { name: "Confidence floor" }).closest("label"),
    ).toHaveAttribute("title", `Validated operating point ${admitted.conf.toFixed(2)}`);
  });

  it("says that no operating point seeds the confidence floor", () => {
    renderStrip({
      operatingPoint: LABEL_ANSWERS.proposals.operating_point,
      filters: { confidence: null, match: "all" },
    });
    expect(
      screen.getByRole("spinbutton", { name: "Confidence floor" }).closest("label"),
    ).toHaveAttribute("title", "No validated operating point");
  });
});

describe("ReviewStrip flags", () => {
  it("counts the image's open flags on the button and opens the panel", () => {
    const h = renderStrip({ flagCount: 2 });
    const button = screen.getByRole("button", { name: /Flag \(2\)/ });
    fireEvent.click(button);
    expect(h.onFlagsOpen).toHaveBeenCalledWith(true);
  });

  it("raises a flag on the focused item with the typed comment, never a blank one", () => {
    const h = renderStrip({ flagsOpen: true });
    expect(
      screen.getByRole("dialog", { name: "Flags on fruit proposal 0.90" }),
    ).toBeInTheDocument();
    const comment = screen.getByRole("textbox", { name: "New flag comment" });
    fireEvent.keyDown(comment, { key: "Enter" });
    expect(h.onFlag).not.toHaveBeenCalled();
    fireEvent.change(comment, { target: { value: "  fruit or gall?  " } });
    fireEvent.keyDown(comment, { key: "Enter" });
    expect(h.onFlag).toHaveBeenCalledWith("fruit or gall?");
  });

  it("names the image as the target when nothing is focused", () => {
    renderStrip({ flagsOpen: true, focused: null });
    expect(screen.getByRole("dialog", { name: "Flags on this image" })).toBeInTheDocument();
  });

  it("lists each open flag with who raised it and resolves it with the reply", () => {
    const h = renderStrip({ flagsOpen: true, flags: [openFlag] });
    expect(screen.getByText("fruit or gall?")).toBeInTheDocument();
    expect(screen.getByText(`${openFlag.by}, ${openFlag.at.slice(0, 10)}`)).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: 'Reply to "fruit or gall?"' }), {
      target: { value: "gall" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Resolve" }));
    expect(h.onResolve).toHaveBeenCalledWith(openFlag.id, "gall");
  });
});
