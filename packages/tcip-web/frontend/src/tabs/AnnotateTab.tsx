import Konva from "konva";
import { useEffect, useMemo, useRef, useState } from "react";
import { Rect } from "react-konva";

import { api, type LoadedLabels, type LoadedSave } from "@/api/client";
import { messageOf, refusalOf } from "@/api/http";
import { subjectColor } from "@/api/subjects";
import {
  type CaptureImage,
  type Gestures,
  NO_GESTURES,
  PANEL_EVENT_LABELS_WRITTEN,
  PROJECT_NOT_OPEN,
  type ProjectNotOpenRefusal,
  type ProposePayload,
  type ServedProposals,
  VERSION_CONFLICT,
  type VersionConflictRefusal,
} from "@/api/types.generated";
import { stateSocket } from "@/api/ws";
import { AnnotateLegend } from "@/components/annotate/AnnotateLegend";
import { AnnotationShapes } from "@/components/annotate/AnnotationShapes";
import { FlagMarks } from "@/components/annotate/FlagMarks";
import { InProgressPolygon } from "@/components/annotate/InProgressPolygon";
import { LayersPanel } from "@/components/annotate/LayersPanel";
import { PointOverlay } from "@/components/annotate/PointOverlay";
import { ProposalShapes } from "@/components/annotate/ProposalShapes";
import { ReviewStrip } from "@/components/annotate/ReviewStrip";
import { SnapIndicator } from "@/components/annotate/SnapIndicator";
import { AnnotateToolbar } from "@/components/AnnotateToolbar";
import { CanvasStage } from "@/components/Canvas/CanvasStage";
import { InCommandRow, InLayersPane, InReviewRow } from "@/components/Dock";
import { NotificationItem } from "@/components/Notifications";
import { TabHeading } from "@/components/TabHeading";
import { useBandSelection } from "@/hooks/useBandSelection";
import { useDisplayPixels } from "@/hooks/useDisplayPixels";
import { useImageBands } from "@/hooks/useImageBands";
import { moveToImage, useImageNav } from "@/hooks/useImageNav";
import { useKeyboardShortcuts } from "@/hooks/useKeyboardShortcuts";
import { usePrefetchAdjacentImages } from "@/hooks/usePrefetchAdjacentImages";
import { useRegionServes } from "@/hooks/useRegionServes";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import { compositeParams } from "@/lib/bandSelection";
import {
  buildAnnotateShapes,
  canvasStateBody,
  computeViewport,
  createCanvasPusher,
  onCanvasStateRequest,
  shapeVisible,
  type CanvasBodyBuilder,
} from "@/lib/canvasSync";
import { boxBounds, boxDraft, draftStrokes } from "@/lib/draftStrokes";
import { applyEditDrag, hitTestEdit, type EditDrag } from "@/lib/editGeometry";
import type { LoadedImage } from "@/lib/imageLoader";
import { serializeCanvas } from "@/lib/labelSerde";
import { currentImage } from "@/lib/paths";
import {
  computePolygonBboxes,
  cutRing,
  findHitPoint,
  belowMinSide,
  pointInRings,
  pointToSegmentDist,
  polygonAt,
  withRing,
} from "@/lib/polygonGeometry";
import {
  decisionTarget,
  flagPlaces,
  flagRequest,
  imageFlags,
  keptItems,
  focusedItem,
  matchTypes,
  NO_MATCHES,
  nearestNeighborOrder,
  proposalGeometry,
  reviewItems,
  sameItem,
  scopedOrder,
  shownProposals,
  stepTarget,
  type ItemFilters,
  type AnnotationItem,
  type ReviewItem,
  type StepScope,
} from "@/lib/reviewItems";
import { reviewSources } from "@/lib/reviewSources";
import { postHeldContributions } from "@/lib/sessionLifecycle";
import { useSubjectColors } from "@/lib/subjectColors";
import {
  firstAttribute,
  dashAt,
  DRAFT_DASH,
  draftColor,
  POINT_HIT_CANVAS,
  PROMPT_POINT_STYLE,
  strokeWidths,
} from "@/lib/symbology";
import { tell } from "@/lib/tell";
import { nextMode } from "@/lib/toolMode";
import { zoomToRect } from "@/lib/viewGeometry";
import { useStore } from "@/store";
import { declaredClient, UNDECLARED_ACTOR } from "@/store/slices/agentActivity";
import {
  canvasImage,
  canvasImageIndex,
  canvasInView,
  canvasOnPage,
  canvasTakesEdits,
  holdsCanvas,
  imageSize,
  LABELS_NOT_LOADED,
  labelsRefusal,
  loadedFor,
} from "@/store/slices/canvas";
import { datasetIdentityChanged, valueTarget } from "@/store/slices/gui";
import {
  isFinished,
  TOOL_ARRAY,
  type DrawingBox,
  type PolygonShape,
  type Proposal,
  type SubjectState,
} from "@/store/types";

const SNAP_RADIUS_CANVAS = 15;
const EDGE_INSERT_THRESHOLD = 6;
const STREAM_MIN_DIST_CANVAS = 6; // screen px between vertices laid down in Stream (freehand) mode

/** What an image's entries in place over the canvas stand for, in the order they show: a save or
 *  load that failed, what Reload answers, and a refused act of each kind (anything drawn, moved,
 *  resized or cut on the canvas, a prompt, a find, and a read of the proposals). */
const CANVAS_SLOTS = ["document", "reload", "gesture", "prompt", "find", "proposals"] as const;

type CanvasSlot = (typeof CANVAS_SLOTS)[number];

/** A kind of act whose refusal stands until an act of the same kind succeeds. */
type ActKind = Exclude<CanvasSlot, "document" | "reload">;

/** The key the image at `imagePath` holds its `slot`'s entry on. */
const canvasKey = (slot: CanvasSlot, imagePath: string): string => `annotate-${slot}:${imagePath}`;

/** The image in view as the store holds it now, which a callback outliving its render reads. */
const liveImage = (): CaptureImage | null => currentImage(useStore.getState().gui.dataset);

/** Refuse a `kind` act on `image`: a failure naming it, standing on its `kind` key while it is the
 *  image in view, and only listed when it is not. */
function refuseAct(kind: ActKind, sentence: string, image: CaptureImage | null): void {
  if (!image) return;
  const inView = liveImage()?.path === image.path;
  tell("failure", "error", sentence, image.name, inView ? canvasKey(kind, image.path) : undefined);
}

/** Resolve the refusal standing on `image`'s `kind` key, once a `kind` act on it succeeds. */
function actSucceeded(kind: ActKind, image: CaptureImage | null): void {
  if (image) useStore.getState().resolveNotification(canvasKey(kind, image.path));
}

/** Resolve what stands on the document and reload keys of the image at `imagePath`, once a load
 *  or save of it lands. */
function documentLanded(imagePath: string): void {
  const { resolveNotification } = useStore.getState();
  resolveNotification(canvasKey("document", imagePath));
  resolveNotification(canvasKey("reload", imagePath));
}

/** Whether the save holding the canvas landed, once it answers; true at once when none holds it. */
const heldSaveLanded = (): Promise<boolean> =>
  useStore.getState().canvas.saving?.landed.promise ?? Promise.resolve(true);

/** Whether the stage takes no gesture now, the canvas taking no edit. */
const stageInert = (): boolean => !canvasTakesEdits(useStore.getState());

export function AnnotateTab() {
  const dataset = useStore((s) => s.gui.dataset);
  const view = useStore((s) => s.gui.view);
  const setView = useStore((s) => s.setView);
  const setMode = useStore((s) => s.setMode);
  const mode = useStore((s) => s.gui.mode);
  const activeSubject = useStore((s) => s.gui.active_subject);
  // The subject registry (subject -> {description?, attributes?}); drives colors (name-derived,
  // GUI-local) and the per-instance attribute editor.
  const registry = useStore((s) => s.registry.subjects);

  const canvas = useStore((s) => s.canvas);
  const onPage = useStore(canvasOnPage);
  const inView = useStore(canvasInView);
  const labelsReason = useStore(labelsRefusal);
  const { width: imgW, height: imgH } = imageSize(canvas);
  const loadLabels = useStore((s) => s.loadLabelsIntoCanvas);
  const setImageStates = useStore((s) => s.setImageStates);
  const setImageState = useStore((s) => s.setImageState);
  const add = useStore((s) => s.add);
  const update = useStore((s) => s.update);
  const drag = useStore((s) => s.drag);
  const remove = useStore((s) => s.remove);
  const splitPolygon = useStore((s) => s.splitPolygon);
  const dragVertex = useStore((s) => s.dragVertex);
  const setFocus = useStore((s) => s.setFocus);
  const undo = useStore((s) => s.undo);
  const redo = useStore((s) => s.redo);
  const setCurrentPolygon = useStore((s) => s.setCurrentPolygon);
  const commitCurrentPolygon = useStore((s) => s.commitCurrentPolygon);
  const holdForSave = useStore((s) => s.holdForSave);
  const releaseSave = useStore((s) => s.releaseSave);
  const cancelSave = useStore((s) => s.cancelSave);
  const rollbackLast = useStore((s) => s.rollbackLast);
  const pushUndo = useStore((s) => s.pushUndo);
  const setActiveSubject = useStore((s) => s.setActiveSubject);
  const chooseValue = useStore((s) => s.chooseValue);
  const colorBy = useStore((s) => s.colorBy);

  const annotateUi = useStore((s) => s.annotateUi);
  const setHoveredPolygon = useStore((s) => s.setHoveredPolygon);
  const startImageSessionTracking = useStore((s) => s.startImageSessionTracking);
  const incrementAnnotationsAdded = useStore((s) => s.incrementAnnotationsAdded);
  const closeSessionInterval = useStore((s) => s.closeSessionInterval);
  const heldContributions = useStore((s) => s.heldContributions);
  const openProjectId = useStore((s) => s.openProject?.id);
  useEffect(() => postHeldContributions(), [heldContributions, openProjectId]);

  const [drawing, setDrawing] = useState<DrawingBox | null>(null);
  // The pointer's last image position. Only the polygon draft and the snap ring read it, so it
  // renders as state in polygon mode alone and every other mode's moves leave the tab as it is.
  const cursorRef = useRef<[number, number] | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  // The cut tool's pending first click: never canvas.currentPolygon, which undo, the mirror and
  // the stream/vertex-placement branches all read as an open polygon in progress.
  const [cutStart, setCutStart] = useState<{
    point: [number, number];
    rings: PolygonShape["rings"];
    subject: string;
  } | null>(null);
  const stageRef = useRef<Konva.Stage | null>(null);
  // Box editing (mirrors polygon vertex editing): a focused box shows handles; a press on
  // one starts a corner-resize / move drag.
  const boxDragRef = useRef<{ idx: number; drag: EditDrag } | null>(null);
  // Index of the point being dragged. A point has no vertices, so repositioning it is the whole
  // edit: one undo snapshot is taken when the drag starts (see onDown), like a box/vertex drag.
  const pointDragRef = useRef<number | null>(null);
  const mountedRef = useRef(true);

  // I/O safety: save() writes the store's loaded document, never the dataset's current image;
  // the image the canvas answers for gates reloads once this mount came to it, loaded or kept.
  const landedRef = useRef(false);
  const [reloadTick, setReloadTick] = useState(0);
  const loadedTickRef = useRef(0);
  // The last image in view the load effect ran for, so the canvas is left once per image come to.
  const leftForRef = useRef<string | null>(null);
  const canvasColumnRef = useRef<HTMLDivElement>(null);
  const agentActivity = useStore((s) => s.agentActivity);
  // The activity already held when this mount began, read past whether the mount loads or keeps.
  const heldAtMountRef = useRef(agentActivity?.seq);

  const imageInView = currentImage(dataset);
  const imgPath = imageInView?.path ?? null;
  const currentImageName = imageInView?.name ?? null;
  const saveDisabled = !imgPath || !inView;

  const bandsInfo = useImageBands(imgPath);
  const bandChoice = useBandSelection(bandsInfo);

  // The canvas and the prefetcher carry one set of band params, so neither warms another render
  // of the image; held per choice so its bands keep one identity across renders.
  const composite = useMemo(() => compositeParams(bandChoice), [bandChoice]);

  const nav = useImageNav();
  const displayPixels = useDisplayPixels();
  usePrefetchAdjacentImages(displayPixels, composite.bands, composite.stretch);

  const [baseFacts, setBaseFacts] = useState<LoadedImage | null>(null);
  const host = useStore((s) => s.canvasHost);
  const setHost = useStore((s) => s.setCanvasHost);
  useEffect(() => () => setHost(null), [setHost]);
  const regions = useRegionServes({
    imagePath: inView ? imgPath : null,
    imgW,
    imgH,
    view,
    host,
    displayPixels,
    baseFacts,
    composite,
  });

  // ── Proposals: every staged set of the image, named in the review strip, and the one review
  // source the selection holds, the only one drawn, paired and decided server-side ──
  const bucket = dataset === null ? null : dataset.bucket;
  const layers = annotateUi.layers;
  const proposalRereads = useStore((s) => s.proposalRereads);
  const rereadProposals = useStore((s) => s.rereadProposals);
  // Each staged set's answer and the chosen source's, whole; `staged` the sets the image holds.
  const [served, setServed] = useState<{
    key: string;
    staged: string[];
    answers: { bucket: string; answer: ServedProposals }[];
  } | null>(null);
  // Proposals pair by document index, so a new document makes the held ones stale: the key
  // carries the re-reads asked for, whichever editor asked.
  const proposalKey = `${imgPath ?? ""}\0${bucket ?? ""}\0${proposalRereads}`;
  useEffect(() => {
    const image = imageInView;
    if (!image) return;
    let canceled = false;
    void (async () => {
      try {
        const staged = (await api.annotate.stagings(image.path)).buckets;
        const buckets = bucket === null || staged.includes(bucket) ? staged : [...staged, bucket];
        const answers = await Promise.all(
          buckets.map((b) => api.annotate.proposals(image.path, b)),
        );
        if (canceled) return;
        actSucceeded("proposals", image);
        setServed({
          key: proposalKey,
          staged,
          answers: answers.map((answer, i) => ({ bucket: buckets[i], answer })),
        });
      } catch (e) {
        if (!canceled) refuseAct("proposals", `Could not load proposals: ${messageOf(e)}`, image);
      }
    })();
    return () => {
      canceled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [proposalKey]);
  // ── Engine prompts: held points and boxes, or a phrase, ask for proposals, never an annotation ──
  const [proposing, setProposing] = useState(false);
  // The bucket whose first proposal is focused once its proposals are served.
  const focusOnServeRef = useRef<string | null>(null);
  useEffect(() => {
    const staged = focusOnServeRef.current;
    if (!served || served.key !== proposalKey || staged === null) return;
    focusOnServeRef.current = null;
    const [first] = served.answers.find((a) => a.bucket === staged)?.answer.proposals ?? [];
    if (!first) return;
    // The strip and the canvas show the selected tool's shape, so the tool follows the answer.
    const shape = proposalGeometry(first)?.shape;
    if (shape && useStore.getState().gui.mode !== shape) setMode(shape);
    setFocus({ kind: "proposal", index: first.index, bucket: staged });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [served]);
  // Prompts held on one image are not carried to the next.
  useEffect(() => {
    useStore.getState().clearPrompts();
  }, [imgPath]);
  /** Send one prompt about the image in view, its proposals staged under the active subject; one
   *  in flight refuses another. While the tab still shows the selection and image the prompt was
   *  sent from, the staged proposals are served with the first focused; otherwise a notice names
   *  the bucket and the view stays. */
  async function sendPrompt(prompt: ProposePayload["prompt"]) {
    const sent = imageInView;
    if (proposing || !sent || !dataset) return;
    const authoring = requireSubject("prompt");
    if (!authoring) return;
    const subject = dataset.subject;
    setProposing(true);
    try {
      const answer = await api.annotate.propose({
        image_path: sent.path,
        subject: authoring,
        user: useStore.getState().user,
        prompt,
      });
      useStore.getState().clearPrompts();
      actSucceeded("prompt", sent);
      const told = (sentence: string) => tell("notice", "info", sentence, sent.name);
      if (answer.kind === "nothing_proposed") {
        told(`No proposal for ${sent.name}.`);
        return;
      }
      const now = useStore.getState().gui.dataset;
      const inView =
        mountedRef.current && now?.subject === subject && currentImage(now)?.path === sent.path;
      if (inView) {
        focusOnServeRef.current = answer.bucket;
        useStore.getState().setLayers({ source: true });
        await chooseSource(answer.bucket);
        rereadProposals();
      } else {
        const noun = answer.proposal_count === 1 ? "proposal" : "proposals";
        told(`${answer.proposal_count} ${noun} for ${sent.name}, staged under ${answer.bucket}.`);
      }
    } catch (e) {
      refuseAct("prompt", `Could not propose: ${messageOf(e)}`, sent);
    } finally {
      if (mountedRef.current) setProposing(false);
    }
  }
  /** Send the held points and boxes, placed and found, as one prompt. */
  function proposeHeld() {
    const { points, boxes, found } = useStore.getState().annotateUi.pendingPrompts;
    if (points.length + boxes.length + found.length === 0) return;
    void sendPrompt({ points, boxes: [...boxes, ...found] });
  }
  /** Ask the detector what the phrase describes on the image in view; its boxes are held as
   *  prompts beside the placed ones, replacing what the previous Find found, for the person to
   *  keep, drop or add to before Propose. */
  async function findByPhrase(phrase: string) {
    const sent = imageInView;
    if (proposing || !sent || !requireSubject("find")) return;
    setProposing(true);
    try {
      const answer = await api.annotate.find({
        image_path: sent.path,
        phrase,
        user: useStore.getState().user,
      });
      actSucceeded("find", sent);
      const told = (sentence: string) => tell("notice", "info", sentence, sent.name);
      if (!mountedRef.current || liveImage()?.path !== sent.path) {
        told(`${answer.boxes.length} found on ${sent.name}, not held.`);
        return;
      }
      useStore.getState().setFoundBoxes(answer.boxes);
      if (answer.boxes.length === 0) told(`Nothing found for "${phrase}".`);
    } catch (e) {
      refuseAct("find", `Could not find: ${messageOf(e)}`, sent);
    } finally {
      if (mountedRef.current) setProposing(false);
    }
  }

  /** Draw `next` as the review source, or none: the selection's bucket, which the backend holds,
   *  moves to it, the photo and its position staying. A refusal stands on the proposals' slot. */
  async function chooseSource(next: string | null) {
    const now = useStore.getState().gui.dataset;
    if (!now || now.bucket === next) return;
    const { dataset_root, subject, date } = now;
    try {
      const { selection } = await api.dataset.select({ dataset_root, subject, date, bucket: next });
      const held = useStore.getState().gui.dataset;
      if (held && !datasetIdentityChanged(held, selection)) {
        useStore.getState().patchGui({ dataset: { ...held, bucket: selection.bucket } });
      }
    } catch (e) {
      refuseAct("proposals", `Could not draw that review source: ${messageOf(e)}`, liveImage());
    }
  }

  const servedNow = served?.key === proposalKey ? served : null;
  const sourceAnswer = servedNow?.answers.find((a) => a.bucket === bucket)?.answer ?? null;
  // The name each staged set was offered under, so a source kept onto a photo that does not
  // stage it reads as it did where it was chosen.
  const offeredNamesRef = useRef(new Map<string, string>());
  const sources = useMemo(
    () =>
      reviewSources(
        servedNow?.answers.filter((a) => servedNow.staged.includes(a.bucket)) ?? [],
        bucket,
        offeredNamesRef.current,
      ),
    [servedNow, bucket],
  );
  useEffect(() => {
    for (const { bucket: offered, name } of sources) {
      if (servedNow?.staged.includes(offered)) offeredNamesRef.current.set(offered, name);
    }
  }, [sources, servedNow]);
  const sourceName = sources.find((s) => s.bucket === bucket)?.name ?? null;
  const sourceHere = sourceAnswer !== null && sourceAnswer.proposals.length > 0;
  // Proposals pair with the canvas's shapes, so none are reviewed beside another image's document.
  const reviewing = inView && layers.source && sourceHere;
  // The canvas and the strip read each proposal with the bucket it came from.
  const proposals: Proposal[] = useMemo(
    () =>
      reviewing && bucket !== null && sourceAnswer
        ? sourceAnswer.proposals.map((p) => ({ ...p, bucket }))
        : [],
    [reviewing, sourceAnswer, bucket],
  );
  const operatingPoint = reviewing ? (sourceAnswer?.operating_point ?? null) : null;
  // A completion mark records whether any proposal served for the image was left undrawn.
  const proposalsUndrawn =
    servedNow?.answers.some(
      (a) => a.answer.proposals.length > 0 && !(reviewing && a.bucket === bucket),
    ) ?? false;
  const scored = proposals.some((p) => p.score !== null);

  // ── The review path: items, filters, order and focus ───────────────────────

  // The confidence floor starts at the source's validated operating point and is the person's
  // to move; the value the person sets stays across photos and dates for that source.
  const [matchFilter, setMatchFilter] = useState<ItemFilters["match"]>("all");
  const [scope, setScope] = useState<StepScope>("all");
  const filters: ItemFilters = {
    confidence:
      annotateUi.confidence && annotateUi.confidence.bucket === bucket
        ? annotateUi.confidence.value
        : operatingPoint?.kind === "conf_admitted"
          ? operatingPoint.conf
          : null,
    match: reviewing ? matchFilter : "all",
  };
  function setFilters(next: ItemFilters) {
    setMatchFilter(next.match);
    if (bucket && next.confidence !== filters.confidence) {
      useStore.getState().setConfidence({ bucket, value: next.confidence });
    }
  }
  const [matchesOf] = useState(matchTypes);
  const matches = useMemo(
    () => matchesOf(onPage, proposals, reviewing),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [onPage.boxes, onPage.polygons, onPage.points, proposals, reviewing],
  );
  // The items are every geometry's: a review steps boxes, polygons and points alike, and the
  // tool follows the focused item.
  const items = useMemo(
    () =>
      reviewItems({
        canvas: onPage,
        proposals,
        matches,
        reviewing,
        flags: onPage.flags,
      }).filter(
        (item) =>
          item.kind !== "annotation" || !layers.hiddenSubjects.includes(item.annotation.subject),
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      onPage.boxes,
      onPage.polygons,
      onPage.points,
      onPage.flags,
      proposals,
      matches,
      reviewing,
      layers.hiddenSubjects,
    ],
  );
  const kept = useMemo(
    () => keptItems(items, filters),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [items, filters.confidence, filters.match],
  );
  const order = useMemo(() => scopedOrder(nearestNeighborOrder(kept), scope), [kept, scope]);
  const drawnProposals = useMemo(
    () => shownProposals(proposals, filters),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [proposals, filters.confidence, filters.match],
  );

  const focused: ReviewItem | null = useMemo(
    () => focusedItem(items, proposals, onPage.focus),
    [items, proposals, onPage.focus],
  );
  // The pointer handlers read the focus as the item the canvas draws handles on, so a proposal
  // pairing with an annotation focuses that annotation for them too; only the tool's own shape.
  const focusedIdx = focused?.kind === "annotation" && focused.shape === mode ? focused.ref : null;

  /** Focus one item: switch the tool to its shape, make its subject active and zoom the view to
   *  it, padded by its own extent (a point by a fortieth of the image's longer side). */
  function focusItem(item: ReviewItem) {
    if (useStore.getState().gui.mode !== item.shape) setMode(item.shape);
    if (item.kind === "proposal") {
      const { index, bucket, subject } = item.proposal;
      setFocus({ kind: "proposal", index, bucket });
      setActiveSubject(subject);
    } else {
      setFocus({ kind: item.shape, index: item.ref });
      setActiveSubject(item.annotation.subject);
    }
    if (!host || imgW <= 0 || imgH <= 0) return;
    const [x0, y0, x1, y1] = item.bbox;
    const pad = Math.max(x1 - x0, y1 - y0, Math.max(imgW, imgH) / 40);
    setView(zoomToRect({ x0, y0, x1, y1 }, { host, imgW, imgH, padX: pad, padY: pad }));
  }

  function stepItem(delta: number) {
    const next = stepTarget(order, focused, delta);
    if (next) focusItem(next);
  }

  function jumpToItem(oneBased: number) {
    const target = order[Math.max(1, Math.min(order.length, oneBased)) - 1];
    if (target) focusItem(target);
  }

  const position = order.findIndex((item) => sameItem(item, focused)) + 1;
  const unreviewedKept = scopedOrder(kept, "unreviewed");

  // What each action acts on is resolved once per render, for availability and for execution.
  const acceptTarget = decisionTarget("accept", focused, unreviewedKept);
  const rejectTarget = decisionTarget("reject", focused, unreviewedKept);

  /** Decide the action's target. A decision on the focused item steps to the next item of the
   *  order once the save lands, as Next does, or focuses nothing when it was the last; one with
   *  nothing focused leaves the focus and the view as they are. */
  async function decide(action: "accept" | "reject") {
    const target = action === "accept" ? acceptTarget : rejectTarget;
    const decided = focused;
    const next = decided ? stepTarget(order, decided, 1) : null;
    let answer: LoadedSave | null = null;
    if (target?.kind === "proposal") {
      const { bucket, index } = target.proposal;
      const verdict = action === "accept" ? "accepted" : "rejected";
      answer = await save({ gestures: { decide: { bucket, verdicts: { [index]: verdict } } } });
    } else if (target?.kind === "confirm") {
      answer = await save({ gestures: {}, confirm: [target.item] });
    }
    if (!answer || !decided || !mountedRef.current) return;
    if (next && !sameItem(next, decided)) focusItem(next);
    else setFocus(null);
  }

  /** Accept every undecided proposal the canvas shows, one save per bucket they come from, and
   *  focus nothing; a save the canvas did not adopt stops the rest. */
  async function acceptAll() {
    const byBucket = new Map<string, number[]>();
    for (const p of drawnProposals)
      byBucket.set(p.bucket, [...(byBucket.get(p.bucket) ?? []), p.index]);
    for (const [own, indices] of byBucket) {
      const verdicts = Object.fromEntries(indices.map((i) => [i, "accepted" as const]));
      const answer = await save({ gestures: { decide: { bucket: own, verdicts } } });
      if (!answer || !mountedRef.current) return;
    }
    setFocus(null);
  }

  /** Edit the focused proposal: it is accepted, and the annotation the answer says it resolved
   *  to, a new one or one already drawn, is focused in its place while this editor is mounted. A
   *  save the canvas did not adopt focuses nothing. */
  async function edit() {
    if (focused?.kind !== "proposal") return;
    const { bucket, index } = focused.proposal;
    await save({
      gestures: { decide: { bucket, verdicts: { [index]: "accepted" } } },
      focusAccepted: index,
    });
  }

  /** Focus the annotation of the adopted canvas that `proposal` resolved to, from the answer's
   *  mapping; part of the adoption itself, so a later context change clears it as any focus. */
  function focusAccepted(answer: LoadedSave, proposal: number) {
    const target = answer.accepted[String(proposal)];
    if (target === undefined) return;
    const adopted = useStore.getState().canvas;
    const item = reviewItems({
      canvas: adopted,
      proposals: [],
      matches: NO_MATCHES,
      reviewing: false,
      flags: adopted.flags,
    }).find((i) => i.kind === "annotation" && i.annotation.index === target);
    if (item) focusItem(item);
  }

  // ── Flags: a comment on the focused item, or on the image when nothing is focused ──
  const [flagsOpen, setFlagsOpen] = useState(false);
  const openFlags = onPage.flags.filter((f) => f.resolution === null);
  const flagMarks = useMemo(
    () => (layers.flags ? flagPlaces(openFlags, drawnProposals) : []),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [onPage.flags, drawnProposals, layers.flags],
  );
  async function raiseFlag(text: string): Promise<boolean> {
    const answer = await save({ gestures: { flag: [flagRequest(text, focused)] } });
    return answer !== null;
  }
  function resolveFlag(id: string, reply: string) {
    void save({ gestures: { resolve: { [id]: reply } } });
  }

  async function markComplete(next: boolean) {
    const subject = dataset?.subject;
    if (!subject) return;
    const stateOf = () => useStore.getState().canvas.completion[subject];
    const before = stateOf();
    await save({
      gestures: {
        complete: { [subject]: next },
        rect: null,
        proposals_hidden: proposalsUndrawn,
      },
    });
    if (before !== "negative" && stateOf() === "negative") {
      useStore.getState().markNegativeConfirmed();
    }
  }

  // The image last shown outlives this mount, so an image left while the tab was away is seen at
  // mount. A failed proposals read of it stands until its read on returning there lands.
  useEffect(() => {
    const { canvasShownImage: left, setCanvasShownImage } = useStore.getState();
    if ((left?.path ?? null) !== imgPath) {
      if (left) {
        const { releaseNotification } = useStore.getState();
        for (const kind of ["gesture", "prompt", "find"] as const) {
          releaseNotification(canvasKey(kind, left.path));
        }
      }
      setCanvasShownImage(imageInView);
    }
    // Drops any drag, and ends a live freehand stream so it can't bleed vertices onto this image.
    settleGestures(left);
    setCutStart(null);
    useStore.getState().setCut(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imgPath]);

  // Leaving polygon mode clears a pending cut and its flag: the gesture and the flag are only
  // meaningful there, and a lingering armed cut would surprise the next mode's own clicks.
  useEffect(() => {
    if (mode !== "polygon") {
      setCutStart(null);
      useStore.getState().setCut(false);
    }
  }, [mode]);

  // Disarming the cut flag, by the toolbar button or the x key, must not leave a pending start
  // with a rubber band pointing at a tool no longer armed; neither caller has cutStart in scope.
  useEffect(() => {
    if (!annotateUi.cut) setCutStart(null);
  }, [annotateUi.cut]);

  useEffect(() => {
    if (mode === "polygon") setCursor(cursorRef.current);
  }, [mode]);

  // ── Live canvas push (agent visibility: capture_live_canvas) ──────────────
  // The ref always holds the freshest closure so the debounced pusher never reads stale state.
  const colorTick = useSubjectColors(); // bumps on a recolor, so swatches recompute below
  const subjectSwatches = useMemo(() => {
    void colorTick; // read only to force recompute; subjectColor() itself needs no argument for it
    return Object.keys(registry).map((name) => ({ name, color: subjectColor(name) }));
  }, [registry, colorTick]);
  const draft = () =>
    draftStrokes({
      mode,
      currentPolygon: onPage.currentPolygon,
      polygonColor: draftColor(activeSubject),
      cutStart: cutStart ? { point: cutStart.point, color: subjectColor(cutStart.subject) } : null,
      cursor,
    });
  const buildCanvasBodyRef = useRef<CanvasBodyBuilder>(() => null);
  buildCanvasBodyRef.current = (full) => {
    const { openProject: project, user } = useStore.getState();
    if (!imageInView || !project) return null;
    // Never push mid-transition: attaching the previous image's still-live shapes to the new
    // image_path would show the agent a false canvas; wait until the loaded identity matches.
    if (!inView) return null;
    return canvasStateBody({
      projectId: project.id,
      image: imageInView,
      canvas,
      viewport: host ? computeViewport(view, host, imgW, imgH) : null,
      mode,
      activeSubject,
      cutArmed: annotateUi.cut,
      user,
      classes: subjectSwatches,
      // A heartbeat sends no geometry; the backend keeps the last full push's for this image.
      shapes: full
        ? buildAnnotateShapes({
            boxes: canvas.boxes,
            polygons: canvas.polygons,
            points: canvas.points,
            draft: draft(),
            drawingBox: drawing,
            focused,
            matches,
            flagMarks,
            mode,
            activeSubject,
            hiddenSubjects: layers.hiddenSubjects,
            colorFor: subjectColor,
            registry,
            colorBy,
            proposals: drawnProposals,
            pendingPrompts: annotateUi.pendingPrompts,
          })
        : null,
    });
  };
  // A push the backend refuses for holding another project open resyncs to the one it holds.
  const canvasPusherRef = useRef(
    createCanvasPusher((b) =>
      api.canvas.pushState(b).catch((e: unknown) => {
        if (refusalOf<ProjectNotOpenRefusal>(e, PROJECT_NOT_OPEN)) stateSocket.resync();
        throw e;
      }),
    ),
  );
  useEffect(() => () => canvasPusherRef.current.dispose(), []);
  // Anything that changes which shapes the canvas draws → full push (geometry travels), except
  // mid-drag/stream where committed geometry re-serializing per tick would jank dense images:
  // those downgrade to heartbeats and the release (drag ref clearing, commit) sends the full.
  useEffect(() => {
    const interacting =
      !!annotateUi.draggingVertex ||
      streamingRef.current ||
      !!drawing ||
      !!boxDragRef.current ||
      pointDragRef.current !== null;
    canvasPusherRef.current.schedule((full) => buildCanvasBodyRef.current(full), !interacting);
  }, [
    canvas.boxes,
    canvas.polygons,
    canvas.points,
    canvas.currentPolygon,
    imgPath,
    mode,
    activeSubject,
    layers.hiddenSubjects,
    annotateUi.cut,
    annotateUi.pendingPrompts,
    annotateUi.draggingVertex,
    drawing,
    cutStart,
    drawnProposals,
    matches,
    canvas.flags,
    focused,
    registry,
    colorBy,
  ]);
  useEffect(() => {
    canvasPusherRef.current.schedule((full) => buildCanvasBodyRef.current(full), false);
  }, [view, host, subjectSwatches, canvas.dirty]);
  useEffect(
    () =>
      onCanvasStateRequest(() => {
        canvasPusherRef.current.schedule((full) => buildCanvasBodyRef.current(full), true);
        canvasPusherRef.current.flush();
      }),
    [],
  );

  // Leaving Stream mode ends any live stream (the in-progress polygon is left for the user).
  useEffect(() => {
    if (!annotateUi.stream) streamingRef.current = false;
  }, [annotateUi.stream]);

  // ── Label load + save ───────────────────────────────────────────────

  /** End a box resize in progress on the canvas of `image` as its release would: one below the
   *  minimum side is undone and refused as a gesture on `image`. Returns whether it was kept. */
  function settleBoxResize(image: CaptureImage | null): boolean {
    const drag = boxDragRef.current;
    if (!drag) return true;
    boxDragRef.current = null;
    didDragRef.current = false;
    const resized = useStore.getState().canvas.boxes[drag.idx];
    if (resized && belowMinSide(resized.x1, resized.y1, resized.x2, resized.y2)) {
      rollbackLast();
      refuseAct("gesture", "Box too small to keep; the resize was undone.", image);
      return false;
    }
    return true;
  }

  /** End the pointer gesture in progress on the canvas of `image` before a save holds the canvas
   *  or the image is left: a resize is settled by its release rule and a draft or other drag is
   *  dropped, so none is released into the hold. */
  function settleGestures(image: CaptureImage | null) {
    settleBoxResize(image);
    setDrawing(null);
    pointDragRef.current = null;
    didDragRef.current = false;
    streamingRef.current = false;
    useStore.getState().setDraggingVertex(null);
  }

  /** Save the current canvas, with any gestures it adjudicates, to the path it was loaded from,
   *  reading the live store and refs so a call mid-transition writes the right image. The
   *  items of `confirm` are named by their position in the very list this save serializes.
   *  An `interactive` save, the default, is refused (null, nothing sent) while the canvas holds
   *  no document of the image in view.
   *  The canvas adopts the answer while the save still holds it and its document is still
   *  loaded; resolves that answer when its image is the one in view, else null. */
  async function save(opts?: {
    interactive?: boolean;
    gestures?: Partial<Gestures>;
    confirm?: AnnotationItem[];
    /** A proposal this save accepts, whose annotation the adoption focuses while the editor that
     *  sent the save is mounted. */
    focusAccepted?: number;
  }): Promise<LoadedSave | null> {
    const interactive = opts?.interactive ?? true;
    const gestures = opts?.gestures;
    const { loaded } = useStore.getState().canvas;
    if (!loaded) return null; // no confirmed load → refuse to overwrite the stored labels
    // The canvas still holds the document this save was built from.
    const stillLoaded = () => useStore.getState().canvas.loaded === loaded;
    // That document is also the image in view's.
    const stillInView = () => stillLoaded() && canvasInView(useStore.getState());
    // A save the person asks for writes only the image they are looking at.
    if (interactive && !stillInView()) return null;
    if (useStore.getState().canvas.saving) return null;
    if (!useStore.getState().canvas.dirty && !gestures) return null;
    settleGestures({ path: loaded.image_path, name: loaded.name });
    const c = useStore.getState().canvas;
    if (!c.dirty && !gestures) return null;

    const { annotations, positions } = serializeCanvas(c);
    let result: LoadedSave;
    const hold = holdForSave(loaded.image_path);
    let owned = false;
    let landed = false;
    try {
      result = await api.annotate.save(
        {
          image_path: loaded.image_path,
          annotations,
          base_mtime: loaded.base_mtime,
          user: useStore.getState().user,
          gestures: {
            ...NO_GESTURES,
            ...gestures,
            ...(opts?.confirm
              ? { confirm: opts.confirm.map((i) => positions[i.shape][i.ref]) }
              : {}),
          },
        },
        hold.controller.signal,
      );
      landed = true;
    } catch (e) {
      // A failure or a cancel of the document the canvas still holds stands on that image's line;
      // a failure of one loaded over since is listed alone.
      const failed = (sentence: string, slot?: "document" | "reload") =>
        tell("failure", "error", sentence, loaded.name, slot && canvasKey(slot, loaded.image_path));
      if (hold.controller.signal.aborted) {
        if (stillLoaded()) {
          tell(
            "notice",
            "warning",
            "Save canceled. If the server had already written it, saving again reports a conflict, and Reload shows what it wrote.",
            loaded.name,
            canvasKey("document", loaded.image_path),
          );
        }
        return null;
      }
      const conflict = refusalOf<VersionConflictRefusal>(e, VERSION_CONFLICT);
      if (conflict) {
        // Someone wrote this file since it loaded: keep the canvas dirty, and offer the choice on
        // its reload line while the canvas holds it; once loaded over, list it.
        if (stillLoaded()) {
          failed(
            `${conflict.message}. Reload to load the latest (discards your unsaved edits), or keep editing.`,
            "reload",
          );
        } else {
          failed(`Save failed for ${loaded.name}: ${conflict.message}`);
        }
        return null;
      }
      if (stillLoaded()) {
        failed(
          `Could not save annotations (${messageOf(e)}). Your edits are kept in the editor; press Save to retry.`,
          "document",
        );
      } else {
        failed(`Save failed: ${loaded.name}'s edits were not written.`);
      }
      return null;
    } finally {
      owned = holdsCanvas(useStore.getState().canvas, hold);
      releaseSave(hold);
      hold.landed.resolve(landed);
    }

    // Dropped: an answer without its hold (loaded over or canceled), or for a document the
    // canvas no longer holds; a held canvas took no edit, whichever editor is mounted.
    if (!owned || !stillLoaded()) return null;
    const inView = stillInView();

    // The canvas was locked in flight, so the answer replaces the content it was built from:
    // document, token, authorship and indices adopted together, as a load adopts them.
    documentLanded(loaded.image_path);
    if (inView) rereadProposals();
    adoptLabels(result.document);
    if (!inView) return null;
    // An editor that has left moves no focus, tool or view.
    if (opts?.focusAccepted !== undefined && mountedRef.current) {
      focusAccepted(result, opts.focusAccepted);
    }
    return result;
  }

  /** Read the image in view's labels again through the one load effect, canceling a load of it
   *  in flight, whatever the canvas holds; a navigation cancels it. */
  function loadAgain() {
    setReloadTick((t) => t + 1);
  }

  /** Re-read the current image's labels, discarding local edits, while the canvas holds a
   *  document. */
  function requestReload() {
    if (useStore.getState().canvas.loaded) loadAgain();
  }

  /** Close the visit of the image being left and save its unsaved edits to the path the canvas's
   *  document belongs to; resolves whether the save holding the canvas landed. */
  function flushLeaving(): Promise<boolean> {
    closeSessionInterval();
    void save({ interactive: false });
    return heldSaveLanded();
  }

  /** Put the image whose document the canvas holds back in view; false when the selection holds
   *  no such image. */
  function returnToCanvasImage(): boolean {
    const index = canvasImageIndex(useStore.getState());
    if (index === -1) return false;
    moveToImage(index);
    return true;
  }

  // Once per write of the image in view's labels, as it arrives: warn under the event's project
  // over unsaved edits to that image's document, and otherwise load the image again.
  useEffect(() => {
    if (!agentActivity || agentActivity.seq === heldAtMountRef.current) return;
    const { event, identity, project_id } = agentActivity.envelope;
    if (event.event_type !== PANEL_EVENT_LABELS_WRITTEN || !imgPath) return;
    const norm = (p: string) => p.replace(/\\/g, "/");
    if (norm(event.image_path) !== norm(imgPath)) return;
    const live = useStore.getState().canvas;
    const loaded = loadedFor(live, imgPath);
    if (!loaded || !live.dirty) {
      loadAgain();
      return;
    }
    const client = declaredClient(identity) ?? UNDECLARED_ACTOR;
    useStore.getState().raiseNotification({
      kind: "notice",
      level: "warning",
      text: {
        sentence: `${client} just updated this image's labels. Reload to load them (discards your unsaved edits), or keep editing.`,
      },
      context: { project: project_id, target: loaded.name },
      key: canvasKey("reload", loaded.image_path),
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [agentActivity?.seq]);

  /** Adopt a loaded or saved document as the canvas, and record what it says of the dataset
   *  subject on the image it names for the image filter. */
  function adoptLabels(labels: LoadedLabels) {
    loadLabels(labels);
    const subject = useStore.getState().gui.dataset?.subject;
    if (subject) setImageState(labels.name, labels.completion[subject]);
  }

  // The states of every image of the selection, read once per selection for the image filter.
  useEffect(() => {
    const subject = dataset?.subject;
    if (!subject) {
      setImageStates({});
      return;
    }
    let canceled = false;
    api.annotate.states(subject).then(
      (r) => {
        if (!canceled) setImageStates(r.states);
      },
      (e: unknown) => {
        if (!canceled && dataset)
          tell(
            "failure",
            "error",
            `Could not read the images' states: ${messageOf(e)}`,
            dataset.date,
          );
      },
    );
    return () => {
      canceled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset?.dataset_root, dataset?.date, dataset?.subject, dataset?.images]);

  // The one load: an image the canvas does not hold yet, or a reload of the one it holds that
  // `loadAgain` asked for.
  useEffect(() => {
    if (!imgPath || !currentImageName) return;
    const live = useStore.getState().canvas;
    const reload = landedRef.current && canvasImage(live) === imgPath;
    const arriving = leftForRef.current !== imgPath;
    // Coming to the image whose edits the canvas holds unsaved, or held by a save still in
    // flight, keeps that canvas rather than saving it again and loading over it.
    const keeping =
      arriving && loadedFor(live, imgPath) !== null && (live.dirty || live.saving !== null);
    leftForRef.current = imgPath;
    // This mount has come to its image: reloads are read as such from here, and its visit opens.
    const cameToImage = () => {
      landedRef.current = true;
      startImageSessionTracking(currentImageName);
    };
    if (keeping) {
      loadedTickRef.current = reloadTick;
      cameToImage();
      return;
    }

    // Already displaying this image and no reload asked for: an unrelated store change (a WS
    // snapshot, a mode or subject toggle) must not re-read the labels and discard unsaved edits.
    if (reload && reloadTick === loadedTickRef.current) return;
    loadedTickRef.current = reloadTick;

    // Switching images saves the image left once per image come to; the next document waits on
    // the save holding the canvas, and one that does not land puts its image back in view.
    const left = reload ? Promise.resolve(true) : arriving ? flushLeaving() : heldSaveLanded();

    let canceled = false;
    void (async () => {
      const loading = api.annotate.load(imgPath).then(
        (labels) => ({ labels }),
        (error: unknown) => ({ error }),
      );
      const landed = await left;
      if (canceled || (!landed && returnToCanvasImage())) return;
      const answer = await loading;
      if (canceled) return;
      if ("labels" in answer) {
        adoptLabels(answer.labels);
        documentLanded(imgPath);
        if (reload) rereadProposals();
        else cameToImage();
        return;
      }
      const failed = (sentence: string) =>
        tell("failure", "error", sentence, currentImageName, canvasKey("document", imgPath));
      const neverLoaded = `${LABELS_NOT_LOADED}: ${messageOf(answer.error)}. Saving is off.`;
      if (reload) {
        const held = loadedFor(useStore.getState().canvas, imgPath) !== null;
        failed(held ? `Reload failed: ${messageOf(answer.error)}` : neverLoaded);
        return;
      }
      // A blank canvas holding no document: a transient load failure never overwrites the labels.
      useStore.getState().clearCanvas(imgPath);
      cameToImage();
      // Reload rereads a loaded document, and the canvas now holds none.
      useStore.getState().releaseNotification(canvasKey("reload", imgPath));
      failed(neverLoaded);
    })();
    return () => {
      canceled = true;
    };
    // Keyed on image identity and reload requests; the actions it calls are ref-based.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imgPath, currentImageName, reloadTick]);

  /** Run a canvas action that adds a shape and count it as added, a kept act, only if the store
   *  took it. */
  function counted(add: () => void) {
    const total = () => {
      const c = useStore.getState().canvas;
      return c.boxes.length + c.polygons.length + c.points.length;
    };
    const before = total();
    add();
    if (total() > before) {
      incrementAnnotationsAdded(1);
      actSucceeded("gesture", liveImage());
    }
  }

  function commitPolygonAndTrack() {
    // Closing always ends a live stream: a double-click's leading clicks re-arm streaming,
    // and a stale flag would immediately stream a fresh polygon from the next mouse move.
    streamingRef.current = false;
    if (commitCurrentPolygon()) {
      incrementAnnotationsAdded(1);
      actSucceeded("gesture", liveImage());
    }
  }

  // Close the visit, save any unsaved edits and send the held visits when the tab unmounts (e.g.
  // switching to another tab). Image-to-image flushing is handled by the load effect above.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      void flushLeaving();
      postHeldContributions();
      mountedRef.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function selectSubjectByIndex(idx: number) {
    // Number keys pick the Nth declared subject (0-based).
    const names = Object.keys(useStore.getState().registry.subjects);
    if (names[idx]) setActiveSubject(names[idx]);
  }

  // The attribute the digits choose a value of; with none, the digits choose a subject.
  const valueAttribute = activeSubject ? firstAttribute(registry, activeSubject) : null;

  /** Choose for the focused annotation of the active subject, else as the value new boxes take,
   *  the value digit `digit` names of the subject's first attribute: 0 unset, N its Nth value. */
  function chooseValueByDigit(digit: number) {
    if (!activeSubject || !valueAttribute) return;
    const value = digit === 0 ? null : valueAttribute.values[digit - 1];
    if (value === undefined) return;
    chooseValue(valueTarget(focused, activeSubject), activeSubject, valueAttribute.name, value);
  }

  // No subject selected → an authored shape has nowhere to attach and the backend save rejects
  // it. Refuse to start a drawing and say so, once (not per click).
  const noSubjectNoticeRef = useRef<string | null>(null);
  /** Show `subject`'s layer when the Layers pane hides it, so no shape is drawn unseen. */
  function showLayer(subject: string) {
    const { hiddenSubjects } = useStore.getState().annotateUi.layers;
    if (hiddenSubjects.includes(subject)) {
      useStore
        .getState()
        .setLayers({ hiddenSubjects: hiddenSubjects.filter((s) => s !== subject) });
    }
  }
  /** The active subject an authored shape attaches to, or null, said once per image, with none, as
   *  a refused `kind` act. */
  function requireSubject(kind: ActKind): string | null {
    if (activeSubject) {
      showLayer(activeSubject);
      return activeSubject;
    }
    if (noSubjectNoticeRef.current !== imgPath) {
      noSubjectNoticeRef.current = imgPath;
      refuseAct(kind, "Choose a subject first.", liveImage());
    }
    return null;
  }

  function multiRingCutRefusal(ringCount: number): string {
    return (
      `This shape covers ${ringCount} separate parts of one object; the cut applies to a ` +
      "single outline. Cut a part in polygon mode after the others are removed, or redraw it."
    );
  }

  const subjectState: SubjectState | null =
    onPage.loaded && dataset?.subject ? onPage.completion[dataset.subject] : null;
  const subjectFinished = isFinished(subjectState);

  const K = ANNOTATE_KEYS;
  useKeyboardShortcuts([
    { keys: K.undo.keys, action: () => undo() },
    { keys: K.redo.keys, action: () => redo() },
    { keys: K.redoAlias.keys, action: () => redo() },
    { keys: K.save.keys, action: () => void save() },
    { keys: K.mode.keys, action: () => setMode(nextMode(mode)) },
    {
      keys: K.accept.keys,
      action: () => void decide("accept"),
      when: () => acceptTarget !== null,
    },
    {
      keys: K.reject.keys,
      action: () => void decide("reject"),
      when: () => rejectTarget !== null,
    },
    { keys: K.edit.keys, action: () => void edit(), when: () => focused?.kind === "proposal" },
    { keys: K.flag.keys, action: () => setFlagsOpen((open) => !open), when: () => inView },
    { keys: K.nextItem.keys, action: () => stepItem(1), when: () => order.length > 0 },
    { keys: K.previousItem.keys, action: () => stepItem(-1), when: () => order.length > 0 },
    {
      keys: K.complete.keys,
      action: () => void markComplete(!subjectFinished),
      when: () => !!dataset?.subject && subjectState !== null,
    },
    {
      keys: K.hideProposals.keys,
      action: () => useStore.getState().setLayers({ source: !layers.source }),
    },
    {
      keys: K.stream.keys,
      action: () => useStore.getState().setStream(!annotateUi.stream),
      when: () => mode === "polygon",
    },
    {
      keys: K.snap.keys,
      action: () => useStore.getState().setSnap(!annotateUi.snap),
      when: () => mode === "polygon",
    },
    {
      keys: K.cut.keys,
      action: () => useStore.getState().setCut(!annotateUi.cut),
      when: () => mode === "polygon",
    },
    {
      keys: K.delete.keys,
      action: () => {
        if (focused?.kind === "annotation") remove(TOOL_ARRAY[focused.shape], focused.ref);
      },
    },
    {
      keys: K.cancel.keys,
      action: () => {
        setCurrentPolygon([]);
        settleGestures(liveImage());
        setFocus(null);
        setCutStart(null);
        useStore.getState().setCut(false);
      },
    },
    // Held-key auto-repeat (~30/s) would queue a full image render per tick: one flip per press.
    {
      keys: K.previous.keys,
      action: (e) => {
        if (!e.repeat) nav.stepImage(-1);
      },
    },
    {
      keys: K.next.keys,
      action: (e) => {
        if (!e.repeat) nav.stepImage(1);
      },
    },
    {
      keys: K.close.keys,
      action: () => commitPolygonAndTrack(),
      when: () => mode === "polygon" && canvas.currentPolygon.length >= 3,
    },
    ...Array.from(K.digit.keys, (key) => ({
      keys: key,
      action: () =>
        valueAttribute ? chooseValueByDigit(Number(key)) : selectSubjectByIndex(Number(key)),
    })),
  ]);

  // ── Snap helper (image-space) ───────────────────────────────────────

  function snapImagePoint(
    ix: number,
    iy: number,
    excludeVertex?: [number, number, number],
  ): [number, number] {
    if (!annotateUi.snap) return [ix, iy];
    const thr = SNAP_RADIUS_CANVAS / view.scale; // image-space radius
    let best: [number, number] | null = null;
    let bestD = thr;
    canvas.polygons.forEach((poly, pi) => {
      poly.rings.forEach((ring, ri) => {
        ring.forEach(([px, py], vi) => {
          if (
            excludeVertex &&
            excludeVertex[0] === pi &&
            excludeVertex[1] === ri &&
            excludeVertex[2] === vi
          )
            return;
          const d = Math.hypot(px - ix, py - iy);
          if (d < bestD) {
            bestD = d;
            best = [px, py];
          }
        });
      });
    });
    return best ?? [ix, iy];
  }

  // ── Mouse handlers ──────────────────────────────────────────────────

  // Set when a press starts a vertex drag / edge insert, so the trailing click of the
  // drag release can't place a vertex or deselect (one gesture, one meaning).
  const didDragRef = useRef(false);
  // True between the start/stop clicks of a freehand (Stream mode) polygon.
  const streamingRef = useRef(false);

  // Presses/clicks outside the image extent are inert for every tool: they author nothing
  // and change no selection. In-progress gestures still clamp to the edge on move/release.
  const outsideImage = (ix: number, iy: number) =>
    imgW > 0 && imgH > 0 && (ix < 0 || iy < 0 || ix > imgW || iy > imgH);

  /** The index of the point nearest (ix, iy) within a point's reach, of the points whose subject
   *  is shown; null when none is. */
  function pointAt(ix: number, iy: number): number | null {
    const shown = canvas.points.flatMap((p, i) =>
      layers.hiddenSubjects.includes(p.subject) ? [] : [i],
    );
    const hit = findHitPoint(
      [ix, iy],
      shown.map((i) => canvas.points[i]),
      POINT_HIT_CANVAS / view.scale,
    );
    return hit === null ? null : shown[hit];
  }

  /** Focus the smallest box the canvas draws that holds (ix, iy), or clear the focus when none
   *  does; whether one was focused. */
  function selectBoxAt(ix: number, iy: number): boolean {
    let hit: number | null = null;
    let hitArea = Infinity;
    for (const [i, b] of canvas.boxes.entries()) {
      const drawn = shapeVisible({
        kind: "box",
        mode,
        subject: b.subject,
        activeSubject,
        focused: i === focusedIdx,
        hiddenSubjects: layers.hiddenSubjects,
      });
      const area = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (drawn && ix >= b.x1 && ix <= b.x2 && iy >= b.y1 && iy <= b.y2 && area < hitArea) {
        hit = i;
        hitArea = area;
      }
    }
    setFocus(hit === null ? null : { kind: "box", index: hit });
    return hit !== null;
  }

  const onDown = (ix: number, iy: number, ev: Konva.KonvaEventObject<MouseEvent>) => {
    if (ev.evt.button !== 0 || stageInert()) return; // right-button drags must not fabricate boxes
    // A press on the canvas takes keyboard focus from whatever control was clicked last, so the
    // canvas's keys answer next.
    canvasColumnRef.current?.focus({ preventScroll: true });
    // A fresh press starts a new gesture: clear the drag flag first. A completed vertex drag
    // fires no trailing click, so without this the stale flag would swallow the next click
    // (e.g. an outside click meant to deselect), forcing a second click.
    didDragRef.current = false;
    if (outsideImage(ix, iy)) return;
    if (mode === "point") {
      // A press on an existing point selects it and picks it up; the whole mark is the handle.
      // Missing every point does nothing here: the click (see onClick) places a new one, so a
      // single click both authors and a press-drag repositions without a mode or modifier.
      const hit = pointAt(ix, iy);
      if (hit !== null) {
        setFocus({ kind: "point", index: hit });
        pushUndo(); // one snapshot per drag; the drag itself pushes none
        pointDragRef.current = hit;
        didDragRef.current = true;
      }
      return;
    }
    if (mode === "box") {
      // Grab a corner or the outline of the already-selected box to resize or move it.
      if (focusedIdx !== null && canvas.boxes[focusedIdx]) {
        const b = canvas.boxes[focusedIdx];
        const drag = hitTestEdit(
          { kind: "box", box: [b.x1, b.y1, b.x2, b.y2] },
          ix,
          iy,
          8 / view.scale,
        );
        if (drag) {
          pushUndo(); // one snapshot per drag; the moves themselves don't push
          boxDragRef.current = { idx: focusedIdx, drag };
          didDragRef.current = true;
          return;
        }
      }
      // Any other press starts a box, inside or over another one too; the release decides
      // whether it was a box or a click that selects (onUp).
      if (!activeSubject) {
        if (!selectBoxAt(ix, iy)) requireSubject("gesture");
        return;
      }
      const cx = Math.max(0, Math.min(imgW || ix, ix));
      const cy = Math.max(0, Math.min(imgH || iy, iy));
      setDrawing({ x1: cx, y1: cy, x2: cx, y2: cy, subject: activeSubject });
      return;
    }
    // Polygon: button press starts either a vertex drag (if clicked within
    // handle radius of a vertex on the selected polygon), an edge insert,
    // or a new vertex add.
    if (canvas.currentPolygon.length === 0 && focusedIdx !== null) {
      if (annotateUi.cut) return; // a cut click is never a vertex grab or an edge insert
      const pi = focusedIdx;
      const poly = canvas.polygons[pi];
      if (!poly) return;
      const vertThr = 8 / view.scale;
      // Try vertex grab, on any ring of the selected annotation.
      for (let ri = 0; ri < poly.rings.length; ri++) {
        const ring = poly.rings[ri];
        for (let vi = 0; vi < ring.length; vi++) {
          const [px, py] = ring[vi];
          if (Math.hypot(px - ix, py - iy) < vertThr) {
            // Capture undo once at drag start; the drag itself uses dragVertex (no
            // per-mousemove undo push, which would otherwise flood the 30-entry stack).
            pushUndo();
            useStore.getState().setDraggingVertex([pi, ri, vi]);
            didDragRef.current = true;
            return;
          }
        }
      }
      // Try edge insert, the nearest edge across every ring; the new vertex joins that ring.
      const edgeThr = EDGE_INSERT_THRESHOLD / view.scale;
      let bestRing = -1;
      let bestEdge = -1;
      let bestDist = edgeThr;
      let bestProj: [number, number] | null = null;
      for (let ri = 0; ri < poly.rings.length; ri++) {
        const ring = poly.rings[ri];
        for (let ei = 0; ei < ring.length; ei++) {
          const [ax, ay] = ring[ei];
          const [bx, by] = ring[(ei + 1) % ring.length];
          const { dist, proj } = pointToSegmentDist(ix, iy, ax, ay, bx, by);
          if (dist < bestDist) {
            bestDist = dist;
            bestRing = ri;
            bestEdge = ei;
            bestProj = proj;
          }
        }
      }
      if (bestRing >= 0 && bestEdge >= 0 && bestProj) {
        const newPts = poly.rings[bestRing].slice();
        newPts.splice(bestEdge + 1, 0, bestProj);
        update("polygons", pi, withRing(poly, bestRing, newPts));
        useStore.getState().setDraggingVertex([pi, bestRing, bestEdge + 1]);
        didDragRef.current = true;
        return;
      }
      // A miss keeps the selection; the click event deselects (one click = one action,
      // never deselect-and-start-a-polygon from the same press).
    }
  };

  // One bbox per polygon (recomputed only when the polygon list changes) lets the hover
  // scan reject most polygons with four comparisons before the O(vertices) ray-cast.
  const polygonBboxes = useMemo(() => computePolygonBboxes(canvas.polygons), [canvas.polygons]);
  // A hidden subject's polygon holds no ring a press can land in; indices stay the canvas's own.
  const hittablePolygons = useMemo(
    () =>
      canvas.polygons.map((p) => (layers.hiddenSubjects.includes(p.subject) ? { rings: [] } : p)),
    [canvas.polygons, layers.hiddenSubjects],
  );

  // rAF-throttle mouse moves: coalesce a burst of pointer events into one update per frame.
  // The ref always holds the freshest closure, so a re-render between scheduling and the
  // frame firing means the callback runs on current, never stale, state.
  const pendingMoveRef = useRef<[number, number] | null>(null);
  const moveRafRef = useRef<number | null>(null);
  const processMoveRef = useRef<(ix: number, iy: number) => void>(() => {});
  processMoveRef.current = (ix: number, iy: number) => {
    cursorRef.current = [ix, iy];
    if (mode === "polygon") setCursor(cursorRef.current);

    // Point drag (repositioning a placed point)
    const pDrag = pointDragRef.current;
    if (pDrag !== null) {
      const p = canvas.points[pDrag];
      if (p) {
        const x = Math.max(0, Math.min(imgW || ix, ix));
        drag("points", pDrag, { ...p, x, y: Math.max(0, Math.min(imgH || iy, iy)) });
      }
      return;
    }

    // Vertex drag
    const dragging = annotateUi.draggingVertex;
    if (dragging) {
      const [pi, ri, vi] = dragging;
      const poly = canvas.polygons[pi];
      if (poly) {
        const [sx, sy] = snapImagePoint(ix, iy, [pi, ri, vi]);
        const clamped: [number, number] = [
          Math.max(0, Math.min(imgW || sx, sx)),
          Math.max(0, Math.min(imgH || sy, sy)),
        ];
        dragVertex(pi, ri, vi, clamped); // no per-move undo push (see onDown drag start)
      }
      return;
    }

    // Streaming (freehand): between the two clicks, drop a vertex each time the pointer has
    // moved far enough, no button held.
    if (streamingRef.current && annotateUi.stream && mode === "polygon") {
      const pts = canvas.currentPolygon;
      const last = pts[pts.length - 1];
      const minD = STREAM_MIN_DIST_CANVAS / view.scale;
      if (!last || Math.hypot(ix - last[0], iy - last[1]) >= minD) {
        const [sx, sy] = snapImagePoint(ix, iy);
        setCurrentPolygon([
          ...pts,
          [Math.max(0, Math.min(imgW || sx, sx)), Math.max(0, Math.min(imgH || sy, sy))],
        ]);
      }
      return;
    }

    // Resizing / moving a selected box
    const bDrag = boxDragRef.current;
    if (bDrag && mode === "box") {
      const b = canvas.boxes[bDrag.idx];
      if (b) {
        const r = applyEditDrag(
          { kind: "box", box: [b.x1, b.y1, b.x2, b.y2] },
          bDrag.drag,
          ix,
          iy,
          imgW || ix,
          imgH || iy,
        );
        boxDragRef.current = { idx: bDrag.idx, drag: r.drag };
        if (r.shape.kind === "box") {
          const [x1, y1, x2, y2] = r.shape.box;
          drag("boxes", bDrag.idx, { ...b, x1, y1, x2, y2 }); // undo captured on down; spread keeps subject/attrs
        }
      }
      return;
    }

    // Box drag (rubber-band stops at the image edge; polygons already clamp)
    if (drawing) {
      const cx = Math.max(0, Math.min(imgW || ix, ix));
      const cy = Math.max(0, Math.min(imgH || iy, iy));
      setDrawing({ ...drawing, x2: cx, y2: cy });
      return;
    }

    // Polygon hover detection (bbox-prefiltered)
    if (mode === "polygon" && canvas.currentPolygon.length === 0) {
      const hover = polygonAt(hittablePolygons, [ix, iy], polygonBboxes);
      if (hover !== annotateUi.hoveredPolygonIdx) setHoveredPolygon(hover);
    }
  };

  const onMove = (ix: number, iy: number) => {
    pendingMoveRef.current = [ix, iy];
    if (moveRafRef.current != null) return;
    moveRafRef.current = requestAnimationFrame(() => {
      moveRafRef.current = null;
      const p = pendingMoveRef.current;
      if (p && !stageInert()) processMoveRef.current(p[0], p[1]);
    });
  };

  useEffect(() => {
    return () => {
      if (moveRafRef.current != null) cancelAnimationFrame(moveRafRef.current);
    };
  }, []);

  const onUp = (ix: number, iy: number) => {
    if (useStore.getState().canvas.saving) return;
    if (pointDragRef.current !== null) {
      pointDragRef.current = null;
      // didDragRef stays set: the trailing click of this release must not place a second point
      // on top of the one just moved (onClick consumes and clears the flag).
      useStore.getState().recomputeDirty(); // the drag flagged dirty per tick without comparing
      actSucceeded("gesture", liveImage());
      canvasPusherRef.current.schedule((full) => buildCanvasBodyRef.current(full), true);
      return;
    }
    if (boxDragRef.current) {
      if (settleBoxResize(liveImage())) {
        actSucceeded("gesture", liveImage());
        useStore.getState().recomputeDirty();
        // The drag suppressed full pushes; the settled geometry ships now.
        canvasPusherRef.current.schedule((full) => buildCanvasBodyRef.current(full), true);
      }
      return;
    }
    if (annotateUi.draggingVertex) {
      useStore.getState().setDraggingVertex(null);
      useStore.getState().recomputeDirty();
      actSucceeded("gesture", liveImage());
      return;
    }
    if (mode === "box" && drawing) {
      const cx = Math.max(0, Math.min(imgW || ix, ix));
      const cy = Math.max(0, Math.min(imgH || iy, iy));
      const [x1, y1, x2, y2] = boxBounds({ ...drawing, x2: cx, y2: cy });
      const s = view.scale;
      if (belowMinSide(x1, y1, x2, y2) || belowMinSide(x1 * s, y1 * s, x2 * s, y2 * s)) {
        // Below the floor in image or screen pixels it is a click, as a hand's press drifts a
        // pixel or two: it selects the box under it or clears the focus.
        selectBoxAt(drawing.x1, drawing.y1);
      } else if (annotateUi.prompt) {
        // Armed, the drawn box is held as a prompt and never becomes a box of the labels.
        if (requireSubject("gesture")) {
          useStore.getState().addPromptBox([x1, y1, x2, y2]);
          actSucceeded("gesture", liveImage());
        }
      } else {
        // A new box takes the active values of its subject and is focused once the store took it.
        const { activeValues } = useStore.getState();
        const attributes = { ...activeValues[drawing.subject] };
        const before = useStore.getState().canvas.boxes.length;
        showLayer(drawing.subject);
        counted(() => add("boxes", { x1, y1, x2, y2, subject: drawing.subject, attributes }));
        if (useStore.getState().canvas.boxes.length > before) {
          setFocus({ kind: "box", index: before });
        }
      }
      setDrawing(null);
    }
  };

  const onClick = (ix: number, iy: number, ev: Konva.KonvaEventObject<MouseEvent>) => {
    if (ev.evt.button !== 0 || stageInert()) return;
    if (outsideImage(ix, iy)) return;
    if (mode === "point") {
      if (didDragRef.current) {
        didDragRef.current = false; // the trailing click of a point select/drag release
        return;
      }
      // One click = one action: an existing selection is dropped first, so a click never both
      // deselects and authors a point (the same rule polygon mode follows).
      if (focusedIdx !== null) {
        setFocus(null);
        return;
      }
      const x = Math.max(0, Math.min(imgW || ix, ix));
      const y = Math.max(0, Math.min(imgH || iy, iy));
      // Armed, the click is held as a prompt and never becomes a point of the labels.
      if (annotateUi.prompt) {
        if (requireSubject("gesture")) {
          useStore.getState().addPromptPoint([x, y]);
          actSucceeded("gesture", liveImage());
        }
        return;
      }
      const subject = requireSubject("gesture");
      if (!subject) return;
      // One click commits it: a point has nothing to drag out and no second vertex to wait for.
      counted(() => add("points", { x, y, subject, attributes: {} }));
      return;
    }
    if (mode !== "polygon") return;
    if (annotateUi.draggingVertex) return;
    if (didDragRef.current) {
      didDragRef.current = false; // the trailing click of a vertex-drag release
      return;
    }

    // Cut: an endpoint is outside the selected ring by definition, so without this branch the
    // click would miss the polygon hit test below and deselect the very shape being cut.
    if (annotateUi.cut) {
      if (!cutStart) {
        // No start pending: a click inside any polygon (re)selects it (an endpoint must fall
        // outside the ring); only a click outside every polygon places the start.
        const hitIdx = polygonAt(hittablePolygons, [ix, iy]);
        if (hitIdx !== null) {
          setFocus({ kind: "polygon", index: hitIdx });
          return;
        }
        if (focusedIdx === null) {
          refuseAct(
            "gesture",
            "Select a polygon to cut, then click two points on either side of it.",
            liveImage(),
          );
          return;
        }
        const { rings, subject } = canvas.polygons[focusedIdx];
        setCutStart({ point: [ix, iy], rings, subject });
        return;
      }
      // Compared by rings reference: an attribute edit keeps it and must not cancel the cut; a
      // geometry edit replaces it and a focus on another polygon names other rings.
      const idx = focusedIdx;
      const current = idx !== null ? canvas.polygons[idx] : null;
      if (idx === null || !current || current.rings !== cutStart.rings) {
        setCutStart(null);
        refuseAct(
          "gesture",
          "The polygon changed since the first click; the cut was canceled. Select it and " +
            "place both points again.",
          liveImage(),
        );
        return;
      }
      if (current.rings.length > 1) {
        setCutStart(null);
        refuseAct("gesture", multiRingCutRefusal(current.rings.length), liveImage());
        return;
      }
      const result = cutRing(current.rings[0], cutStart.point, [ix, iy]);
      if ("reason" in result) {
        setCutStart(null);
        refuseAct("gesture", result.reason, liveImage());
        return;
      }
      counted(() => splitPolygon(idx, result.rings));
      setCutStart(null);
      return;
    }

    // Stream (freehand): click starts laying vertices, click again pauses (the polygon stays
    // open, resume with another click), and double-click closes it, exactly like non-stream
    // drawing. The button is never held; right-click (onContextMenu) cancels outright.
    if (annotateUi.stream) {
      if (streamingRef.current) {
        streamingRef.current = false; // pause: closing is double-click's job, same as always
        return;
      }
      // Selection parity with Stream off: when no polygon is in progress, a click on an
      // existing polygon selects it, and empty space deselects before anything streams.
      if (canvas.currentPolygon.length === 0) {
        const hit = polygonAt(hittablePolygons, [ix, iy]);
        if (hit !== null) {
          setFocus({ kind: "polygon", index: hit });
          return;
        }
        if (focusedIdx !== null) {
          setFocus(null); // one click = one action: deselect first, stream on the next click
          return;
        }
      }
      if (canvas.currentPolygon.length === 0 && !requireSubject("gesture")) return;
      const [sx, sy] = snapImagePoint(ix, iy);
      setCurrentPolygon([...canvas.currentPolygon, [sx, sy]]); // a new polygon or a resumed one
      streamingRef.current = true;
      return;
    }

    // Placing vertices into a new polygon
    if (canvas.currentPolygon.length > 0) {
      const [sx, sy] = snapImagePoint(ix, iy);
      setCurrentPolygon([...canvas.currentPolygon, [sx, sy]]);
      return;
    }

    // Not currently drawing: clicking on any part of a polygon selects the whole annotation
    const hit = polygonAt(hittablePolygons, [ix, iy]);
    if (hit !== null) {
      setFocus({ kind: "polygon", index: hit });
      return;
    }
    // Clicked empty space with nothing selected: start a new polygon
    if (focusedIdx === null) {
      if (!requireSubject("gesture")) return;
      const [sx, sy] = snapImagePoint(ix, iy);
      setCurrentPolygon([[sx, sy]]);
    } else {
      // Already had a selection and click didn't land on a polygon → deselect
      setFocus(null);
    }
  };

  const onDoubleClick = (ix: number, iy: number) => {
    if (canvas.saving || outsideImage(ix, iy)) return;
    if (mode !== "polygon") return;
    streamingRef.current = false; // a double-click ends laying even when too short to close
    if (canvas.currentPolygon.length >= 3) {
      commitPolygonAndTrack();
    }
  };

  const onContextMenu = (ix: number, iy: number, ev: Konva.KonvaEventObject<MouseEvent>) => {
    ev.evt.preventDefault();
    if (canvas.saving || outsideImage(ix, iy)) return;
    // Armed, a right-click drops the held prompt under the cursor: a point within its grab
    // radius, else the smallest box holding the cursor.
    if (annotateUi.prompt) {
      const { points, boxes, found } = annotateUi.pendingPrompts;
      const reach = POINT_HIT_CANVAS / view.scale;
      const pointHit = points.findIndex(([x, y]) => Math.hypot(x - ix, y - iy) <= reach);
      if (pointHit !== -1) {
        useStore.getState().removePromptPoint(pointHit);
        return;
      }
      const holding = [
        ...boxes.map((b, i) => ({ found: false, i, b })),
        ...found.map((b, i) => ({ found: true, i, b })),
      ]
        .filter(({ b }) => ix >= b[0] && ix <= b[2] && iy >= b[1] && iy <= b[3])
        .sort(
          (p, q) => (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]) - (q.b[2] - q.b[0]) * (q.b[3] - q.b[1]),
        );
      if (holding.length > 0) {
        const hit = holding[0];
        if (hit.found) useStore.getState().removeFoundBox(hit.i);
        else useStore.getState().removePromptBox(hit.i);
        return;
      }
    }
    // Point mode: right-click deletes the point under the cursor (a box's right-click delete,
    // scoped to one coordinate). Nothing under the cursor just clears the selection.
    if (mode === "point") {
      const hit = pointAt(ix, iy);
      if (hit !== null) remove("points", hit);
      else setFocus(null);
      return;
    }
    // A pending cut has no open polygon, so without this branch a right-click inside the
    // selected polygon reaches its delete below and the cancel gesture deletes the parent.
    if (cutStart) {
      setCutStart(null);
      return;
    }
    // Right-click cancels an in-progress / streaming polygon first
    if (mode === "polygon" && (canvas.currentPolygon.length > 0 || streamingRef.current)) {
      streamingRef.current = false;
      setCurrentPolygon([]);
      return;
    }
    // Polygon mode + selected polygon: try vertex delete, then polygon delete
    if (mode === "polygon" && focusedIdx !== null) {
      const pi = focusedIdx;
      const poly = canvas.polygons[pi];
      if (poly) {
        const vertThr = 10 / view.scale;
        for (let ri = 0; ri < poly.rings.length; ri++) {
          const ring = poly.rings[ri];
          for (let vi = 0; vi < ring.length; vi++) {
            const [px, py] = ring[vi];
            if (Math.hypot(px - ix, py - iy) < vertThr) {
              if (ring.length > 3) {
                const newPts = ring.slice();
                newPts.splice(vi, 1);
                update("polygons", pi, withRing(poly, ri, newPts));
              } else if (poly.rings.length > 1) {
                // Below a triangle the ring is no longer a contour: drop that part, keep the rest
                // of the annotation (only the last remaining part takes the whole shape with it).
                update("polygons", pi, { ...poly, rings: poly.rings.filter((_, i) => i !== ri) });
              } else {
                remove("polygons", pi);
              }
              return;
            }
          }
        }
        if (pointInRings([ix, iy], poly.rings)) {
          remove("polygons", pi);
          return;
        }
      }
      setFocus(null);
      return;
    }
    // Box right-click delete, box mode only.
    if (mode === "box") {
      for (let i = 0; i < canvas.boxes.length; i++) {
        const b = canvas.boxes[i];
        if (layers.hiddenSubjects.includes(b.subject)) continue;
        if (ix >= b.x1 && ix <= b.x2 && iy >= b.y1 && iy <= b.y2) {
          remove("boxes", i);
          return;
        }
      }
    }
    // Non-selected polygon right-click delete (polygon mode)
    if (mode === "polygon") {
      const hit = polygonAt(hittablePolygons, [ix, iy]);
      if (hit !== null) remove("polygons", hit);
    }
  };

  // ── Symbology (scale-dependent) ─────────────────────────────────────

  const widths = useMemo(() => strokeWidths(view.scale), [view.scale]);
  const { boxStroke, polyStroke, vertR } = widths;

  if (!imgPath || !currentImageName) {
    return (
      <div className="flex-1 flex flex-col min-h-0">
        <InCommandRow>
          <AnnotateToolbar
            onSave={() => void save()}
            onCancelSave={cancelSave}
            saveDisabled={saveDisabled}
            dirty={canvas.dirty}
            bandChoice={bandChoice}
            subjectState={null}
            onComplete={(next) => void markComplete(next)}
            proposing={proposing}
            onPhrase={(phrase) => void findByPhrase(phrase)}
            onPropose={proposeHeld}
          />
        </InCommandRow>
        <InLayersPane>
          <LayersPanel focused={null} source={null} />
        </InLayersPane>
        <div className="relative flex-1 flex items-center justify-center bg-tcip-canvas px-4">
          <p className="text-tcip-muted">No image. Choose a date with images.</p>
        </div>
      </div>
    );
  }

  const imageUrl = imgPath ? api.images.url(imgPath, displayPixels, composite) : null;

  const hoveredIdx = annotateUi.hoveredPolygonIdx;
  const draggingIdx = annotateUi.draggingVertex?.[0];
  const boxDraftScene = drawing ? boxDraft(drawing, subjectColor) : null;
  // Only a focused proposal changes how a proposal draws, so a drag of an annotation, whose item
  // is new every frame, leaves the proposals' props, and so their nodes, untouched.
  const proposalFocus = focused?.kind === "proposal" ? focused : null;

  return (
    <div className="flex-1 flex flex-col min-h-0">
      <TabHeading tab="annotate" />
      <InCommandRow>
        <AnnotateToolbar
          onSave={() => void save()}
          onCancelSave={cancelSave}
          saveDisabled={saveDisabled}
          dirty={canvas.dirty}
          bandChoice={bandChoice}
          subjectState={subjectState}
          onComplete={(next) => void markComplete(next)}
          proposing={proposing}
          onPhrase={(phrase) => void findByPhrase(phrase)}
          onPropose={proposeHeld}
        />
      </InCommandRow>
      <InReviewRow>
        <ReviewStrip
          sources={sources}
          source={bucket}
          onSource={(next) => void chooseSource(next)}
          reviewing={reviewing}
          scored={scored}
          sourceEmpty={bucket !== null && servedNow !== null && !sourceHere}
          operatingPoint={operatingPoint}
          filters={filters}
          onFilters={setFilters}
          scope={scope}
          onScope={setScope}
          canAccept={acceptTarget !== null}
          canReject={rejectTarget !== null}
          flagRefusal={labelsReason}
          scopeCounts={{
            all: kept.length,
            unreviewed: unreviewedKept.length,
            flagged: scopedOrder(kept, "flagged").length,
          }}
          flagCount={openFlags.length}
          flags={focused ? focused.flags : imageFlags(onPage.flags)}
          flagsOpen={flagsOpen}
          onFlagsOpen={setFlagsOpen}
          onFlag={raiseFlag}
          onResolve={resolveFlag}
          focused={focused}
          position={position}
          total={order.length}
          onStep={stepItem}
          onJump={jumpToItem}
          onAccept={() => void decide("accept")}
          acceptAllCount={drawnProposals.length}
          onAcceptAll={() => void acceptAll()}
          onEdit={() => void edit()}
          onReject={() => void decide("reject")}
        />
      </InReviewRow>
      <InLayersPane>
        <LayersPanel
          focused={focused}
          source={
            sourceName === null
              ? null
              : { name: sourceName, count: sourceAnswer?.proposals.length ?? 0 }
          }
        />
      </InLayersPane>
      <div className="flex-1 flex min-h-0">
        <div
          ref={canvasColumnRef}
          tabIndex={-1}
          className="relative flex-1 flex flex-col min-h-0 min-w-0 outline-none"
        >
          <CanvasStage
            imageUrl={imageUrl}
            imagePath={imgPath}
            imgWidth={imgW}
            imgHeight={imgH}
            regions={regions}
            onBaseFacts={setBaseFacts}
            onHostSize={setHost}
            onStageRef={(st) => (stageRef.current = st)}
            onPixelDown={onDown}
            onPixelMove={onMove}
            onPixelUp={onUp}
            onPixelClick={onClick}
            onPixelDoubleClick={onDoubleClick}
            onPixelContextMenu={onContextMenu}
            overlay={
              <>
                {/* In-progress polygon and pending cut, each rubber-banding to the cursor */}
                <InProgressPolygon strokes={draft()} strokeW={polyStroke} vertR={vertR} />

                {/* Held prompts: each point and box waiting for Propose */}
                {annotateUi.pendingPrompts.points.map(([x, y], i) => (
                  <PointOverlay
                    key={`prompt-point-${i}`}
                    point={{ x, y }}
                    stroke={draftColor(activeSubject)}
                    style={PROMPT_POINT_STYLE}
                    coreR={widths.pointCoreR}
                    tickInner={widths.pointTickInner}
                    tickOuter={widths.pointTickOuter}
                    lineW={widths.scaleLineW * 1.6}
                    labelSize={widths.labelSize}
                    label={null}
                  />
                ))}
                {[...annotateUi.pendingPrompts.boxes, ...annotateUi.pendingPrompts.found].map(
                  ([x1, y1, x2, y2], i) => (
                    <Rect
                      key={`prompt-box-${i}`}
                      x={x1}
                      y={y1}
                      width={x2 - x1}
                      height={y2 - y1}
                      stroke={draftColor(activeSubject)}
                      strokeWidth={boxStroke}
                      dash={dashAt(DRAFT_DASH, boxStroke)}
                    />
                  ),
                )}

                {/* Box draft */}
                {boxDraftScene && (
                  <Rect
                    x={boxDraftScene.bounds[0]}
                    y={boxDraftScene.bounds[1]}
                    width={boxDraftScene.bounds[2] - boxDraftScene.bounds[0]}
                    height={boxDraftScene.bounds[3] - boxDraftScene.bounds[1]}
                    stroke={boxDraftScene.color}
                    strokeWidth={boxStroke}
                    dash={dashAt(DRAFT_DASH, boxStroke)}
                  />
                )}

                {/* Snap indicator */}
                {annotateUi.snap && cursor && mode === "polygon" && (
                  <SnapIndicator
                    cursor={cursor}
                    polygons={onPage.polygons}
                    scale={view.scale}
                    radius={SNAP_RADIUS_CANVAS / view.scale}
                  />
                )}
              </>
            }
          >
            <ProposalShapes proposals={drawnProposals} focused={proposalFocus} widths={widths} />
            {/* Committed shapes: memoized, cursor-independent (see AnnotationShapes) */}
            <AnnotationShapes
              boxes={onPage.boxes}
              polygons={onPage.polygons}
              points={onPage.points}
              mode={mode}
              activeSubject={activeSubject}
              matches={matches}
              focused={focused}
              hoveredIdx={hoveredIdx}
              draggingIdx={draggingIdx}
              hiddenSubjects={layers.hiddenSubjects}
              widths={widths}
              registry={registry}
              colorBy={colorBy}
            />
            <FlagMarks places={flagMarks} size={widths.labelSize} />
          </CanvasStage>

          {/* Below the toolbar's menus, which drop over the canvas, and above the Legend pill:
            the canvas's entries. DOM order follows the reading order, top-left before the Legend
            at bottom-left. */}
          <div className="pointer-events-none absolute top-3 right-3 bottom-14 left-3 z-10 flex flex-col items-start gap-2">
            <div className="pointer-events-auto flex flex-col gap-1 self-stretch rounded-md border border-tcip-border bg-tcip-panel/95 px-3 py-1.5 empty:hidden">
              {CANVAS_SLOTS.map((slot) => (
                <NotificationItem
                  key={slot}
                  placement="in place"
                  entryKey={canvasKey(slot, imgPath)}
                  afterDismiss={() => canvasColumnRef.current?.focus()}
                  action={slot === "reload" ? { label: "Reload", run: requestReload } : undefined}
                />
              ))}
            </div>
          </div>

          <AnnotateLegend
            registry={registry}
            activeSubject={activeSubject}
            colorBy={colorBy}
            hiddenSubjects={layers.hiddenSubjects}
            source={reviewing ? sourceName : null}
          />
        </div>
      </div>
    </div>
  );
}
