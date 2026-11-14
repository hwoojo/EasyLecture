"""Verify completed-page output and report timings for the paired experiments."""
import json
from pathlib import Path

from lecture2doc.storage import digest


def record(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["visual_error"] is None
    frames = {frame["id"]: frame for frame in manifest["source_frames"]}
    restored = {item["board_page_id"]: item for item in manifest["page_reconstructions"]}
    pages = []
    for page in manifest["board_pages"]:
        frame = frames[page["selected_frame_id"]]
        result = restored[page["id"]]
        pages.append({
            "start": page["start"], "end": page["end"], "selected_time": frame["time"],
            "a_sha256": digest(root / frame["image"]), "b_sha256": digest(root / result["image"]),
            "b_status": result["status"], "b_reason": result["reason"],
            "b_sources": result["source_frame_ids"],
        })
    return manifest, pages


def main():
    root = Path(__file__).resolve().parent
    groups = {
        "fast": [root / name for name in ("before", "after-diagnostic", "after-cold", "after")],
        "deep": [root / name for name in ("deep-before", "deep-after")],
        "partial": [root.parent / "darmstadt-boundary-v2" / "physics-fast", root / "physics-after"],
    }
    summary = {}
    for name, paths in groups.items():
        if not all((path / "manifest.json").is_file() for path in paths):
            continue
        baseline, expected = record(paths[0])
        assert expected, name
        timings = {}
        for path in paths:
            manifest, actual = record(path)
            assert manifest["source"]["sha256"] == baseline["source"]["sha256"]
            assert manifest["config"] == baseline["config"]
            assert manifest["board_states"] == baseline["board_states"]
            assert actual == expected, path
            timings[path.name] = {
                "elapsed_seconds": manifest["elapsed_seconds"],
                "timings": manifest["timings"],
                "diagnostic_count": len(manifest["reconstructed_boards"]),
            }
        summary[name] = {
            "source_sha256": baseline["source"]["sha256"],
            "duration": baseline["source"]["duration"],
            "resolution": [baseline["source"]["width"], baseline["source"]["height"]],
            "frames": len(baseline["source_frames"]), "pages": expected, "runs": timings,
        }
    (root / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary.items():
        print(name, len(result["pages"]), "identical pages",
              {key: val["elapsed_seconds"] for key, val in result["runs"].items()})


if __name__ == "__main__":
    main()
