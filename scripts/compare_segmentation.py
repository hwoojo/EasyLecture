"""Replay frozen AccessMath intervals with optional pretrained observation masks."""
import argparse
from importlib import import_module
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from easylecture.pages import build_pages, group_pages
from easylecture.page_restore import restore_page
from easylecture.storage import digest, read, write
from easylecture.vision import Config, crop, measure_features, small
from accessmath_evaluate import predicted_ink, score
from accessmath_run import hardlink_or_copy

DATA = Path("experiments/ab-refinement")
MODELS = {
    "mediapipe": ("segmentation_mediapipe", "MediaPipe"),
    "yolo": ("segmentation_yolo", "Yolo"),
    "pphumanseg": ("segmentation_pphumanseg", "PPHumanSeg"),
    "lecturenet": ("segmentation_lecturenet", "LectureNet"),
}


def load(name):
    if name is None:
        return None
    module, cls = MODELS[name]
    return getattr(import_module(module), cls)()


def checkpoint(model):
    if model is None:
        return None
    path = getattr(model, "model_path", None)
    if path is None:
        return {"adapter": type(model).__name__}
    path = Path(path)
    return {"adapter": type(model).__name__, "file": path.name, "sha256": digest(path)}


def compare(root, person, ink, person_stage="both", inputs=None):
    rows, model_times = [], []
    if inputs is None:
        inputs = [(lecture, DATA / f"a-{lecture}",
                   DATA / f"real-intervals0{index}/frozen-inputs.json")
                  for index, lecture in enumerate(("lecture01", "lecture02"), 1)]
    for lecture, record, frozen in inputs:
        manifest = read(record / "manifest.json")
        config = Config(**manifest["config"])
        config.reconstruction = True
        frames = {f["id"]: f for f in manifest["source_frames"]}
        proposals = read(frozen)["proposals"]

        def observer(model):
            masks = {}

            def observe(frame_id, image, shape):
                if frame_id not in masks:
                    started = perf_counter()
                    native = np.asarray(model(image))
                    model_times.append(perf_counter() - started)
                    if native.shape != image.shape[:2]:
                        raise ValueError(f"Unexpected mask geometry: {native.shape}")
                    masks[frame_id] = cv2.resize(
                        crop(native.astype(np.uint8), config.roi),
                        shape[::-1], interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                return masks[frame_id]
            return observe

        observe_person = observer(person) if person is not None else None
        observe_ink = observer(ink) if ink is not None else None
        person_for_a = observe_person if person_stage in ("a", "both") else None
        person_for_b = observe_person if person_stage in ("b", "both") else None
        for number, proposal in enumerate(proposals):
            folder = root / f"{lecture}-{number:02d}"
            folder.mkdir()
            clip = [frames[fid] for fid in proposal["frame_ids"]]
            clip_frames = {f["id"]: f for f in clip}
            for frame in clip:
                target = root / frame["image"]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    hardlink_or_copy(record / frame["image"], target)
            if person_for_a is None and ink is None:
                grouped = build_pages(root, folder, clip, config, proposal["end"], ())
            else:
                packed = {"ink": [], "mask": [], "sharp": []}
                for frame in clip:
                    full = cv2.imread(str(root / frame["image"]))
                    image = small(full, config)
                    m = measure_features(image, config.board)
                    shape = image.shape[:2]
                    fg = person_for_a(frame["id"], full, shape) if person_for_a else m["foreground"]
                    writing = observe_ink(frame["id"], full, shape) if observe_ink else m["ink"]
                    packed["ink"].append(np.packbits(writing))
                    packed["mask"].append(np.packbits(fg))
                    packed["sharp"].append(m["ink_sharpness"])
                grouped = group_pages(clip, {**{k: np.asarray(v) for k, v in packed.items()},
                                              "shape": shape}, config, proposal["end"], (), folder)
            pages = grouped["pages"]
            row = dict(lecture=lecture, case=number, start=proposal["start"], end=proposal["end"],
                       pages=len(pages), directory=folder.name)
            rows.append(row)
            if proposal.get("expect_no_page"):
                row["expected_empty"] = True
                row["status"] = "unexpected_page" if pages else "correct_empty"
                if pages:
                    frame = clip_frames[pages[-1]["selected_frame_id"]]
                    row["selected"] = frame["time"]
                    cv2.imwrite(str(folder / "comparison.jpg"),
                                cv2.imread(str(root / frame["image"])))
                print(lecture, number, len(pages), row["status"], flush=True)
                continue
            if not pages:
                row["status"] = "no_page"
                continue
            page = pages[-1]
            for field, suffix in (("terminal_ink_mask", "target.png"),
                                  ("analysis_board_mask", "board.png"),
                                  ("terminal_absence_evidence", "evidence.npz")):
                page[field] = (folder / f'{page["id"]}.{suffix}').relative_to(root).as_posix()
            state = dict(id="interval", scene=0, start=proposal["start"], end=proposal["end"],
                         source_frame_ids=proposal["frame_ids"], quality_flags=[],
                         boundary_reason="end_of_interval")
            result = restore_page(root, folder, page, clip_frames, config, grouped["policy"], [state],
                                  person_observation=person_for_b, ink_observation=observe_ink)
            # The outside frame and its board geometry are evaluation inputs only.
            ref = cv2.imread(str(record / frames[proposal["reference_frame_id"]]["image"]))
            a_frame = clip_frames[page["selected_frame_id"]]
            a = cv2.imread(str(root / a_frame["image"]))
            b = cv2.imread(str(root / result["image"]))
            board = cv2.imread(str(record / proposal["parent_board"]), 0)
            shape = ref.shape[:2]
            valid = cv2.resize(board, shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            # The shared evaluator detects dark strokes. Invert chalk footage
            # for scoring only, leaving the original A/B pixels untouched.
            def evaluation_ink(image):
                return predicted_ink(cv2.bitwise_not(image) if proposal.get("ink_polarity") == "light"
                                     else image, shape, 10)

            truth = evaluation_ink(ref) & valid
            row.update(status=result["status"], reason=result["reason"], selected=a_frame["time"],
                       provenance=result["provenance"], metrics={
                           name: score(evaluation_ink(image), truth, valid)
                           for name, image in (("A", a), ("B", b))
                       })
            overlay = a.copy()
            analysis = small(a, config)
            mask = (observe_person(a_frame["id"], a, analysis.shape[:2]) if observe_person
                    else measure_features(analysis, config.board)["foreground"])
            region = crop(overlay, config.roi)
            covered = cv2.resize(mask.astype(np.uint8), region.shape[:2][::-1],
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
            region[covered] = region[covered] // 2 + np.array([0, 0, 127], dtype=np.uint8)
            if observe_ink:
                writing = observe_ink(a_frame["id"], a, analysis.shape[:2])
                detected = cv2.resize(writing.astype(np.uint8), region.shape[:2][::-1],
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                region[detected & ~covered] = (region[detected & ~covered] // 2
                                                + np.array([0, 127, 0], dtype=np.uint8))
            cv2.imwrite(str(folder / "comparison.jpg"), np.hstack([
                cv2.resize(image, (480, 270)) for image in (a, overlay, b, ref)
            ]))
            print(lecture, number, len(pages), row["status"],
                  {k: round(v["f1"], 4) for k, v in row["metrics"].items()}, flush=True)
    if not rows:
        raise ValueError("No frozen intervals to compare")
    scored = [r for r in rows if not r.get("expected_empty")]
    averages = {
        stage: {metric: mean(r["metrics"][stage][metric] if "metrics" in r else 0 for r in scored)
                for metric in ("recall", "precision", "f1")}
        for stage in ("A", "B")
    } if scored else {}
    return dict(cases=rows, averages=averages, model_calls=len(model_times),
                mean_model_ms=1000 * mean(model_times) if model_times else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--person", choices=("mediapipe", "yolo", "pphumanseg"))
    parser.add_argument("--person-stage", choices=("a", "b", "both"), default="both")
    parser.add_argument("--ink", choices=("lecturenet",))
    parser.add_argument("--record", type=Path, help="optional alternate AccessMath record")
    parser.add_argument("--frozen", type=Path, help="frozen-inputs.json for --record")
    args = parser.parse_args()
    if (args.record is None) != (args.frozen is None):
        parser.error("--record and --frozen must be given together")
    inputs = [(args.record.name, args.record, args.frozen)] if args.record else None
    person, ink = load(args.person), load(args.ink)
    args.out.mkdir(parents=True)
    started = perf_counter()
    result = compare(args.out, person, ink, args.person_stage, inputs)
    write(args.out / "results.json", dict(person=args.person, ink=args.ink,
                                        person_stage=args.person_stage if person is not None else None,
                                        checkpoints={"person": checkpoint(person), "ink": checkpoint(ink)},
                                        seconds=perf_counter() - started, **result))


if __name__ == "__main__":
    main()
