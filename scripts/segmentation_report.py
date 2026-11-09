"""Render comparison outputs made by compare_segmentation.py."""
import argparse
import html
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    runs = []
    for path in sorted(root.glob("*/results.json")):
        run = json.loads(path.read_text())
        if "averages" in run and "cases" in run:
            runs.append((path.parent.name, run))
    output = ["""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>AccessMath 세그멘테이션 비교</title>
<style>body{max-width:1280px;margin:2rem auto;padding:0 1rem;font:16px system-ui}
img{width:100%;height:auto}table{border-collapse:collapse}td,th{padding:.4rem;border:1px solid #aaa}
section{margin-bottom:2rem}</style>
<h1>AccessMath 세그멘테이션 비교</h1>
<p>동일한 실제 가림 구간에서 다시 생성한 A/B를 구간 밖 참고 원본으로 평가했습니다.</p>
<table><tr><th>실행<th>A R / P / F1<th>B R / P / F1<th>평균 모델 시간 (ms)"""]
    for name, run in runs:
        cells = [
            (" / ".join(f"{run['averages'][stage][metric]:.2%}"
                        for metric in ("recall", "precision", "f1"))
             if stage in run["averages"] else "—")
            for stage in ("A", "B")
        ]
        runtime = run.get("mean_model_ms")
        output.append(f"<tr><td>{html.escape(name)}<td>{cells[0]}<td>{cells[1]}<td>"
                      + (f"{runtime:.1f}" if runtime is not None else "—"))
    output.append("</table>")
    if (root / "same-frame-masks.jpg").is_file():
        output.append('<h2>동일 프레임의 마스크</h2>'
                      '<img src="same-frame-masks.jpg" alt="동일 원본에 적용한 가림 마스크 비교">')
    cases = sorted({(row["lecture"], row["case"]) for _, run in runs for row in run["cases"]})
    for lecture, case in cases:
        output.append(f"<section><h2>{lecture} · 구간 {case + 1}</h2>")
        for name, run in runs:
            row = next((r for r in run["cases"] if (r["lecture"], r["case"]) == (lecture, case)), None)
            if row is None:
                continue
            output.append(f"<h3>{html.escape(name)} · {row['start']:.3f}–{row['end']:.3f}초</h3>")
            if "metrics" not in row:
                if row.get("expected_empty"):
                    output.append(f"<p>완성 판서 없음 · 출력 {row['pages']}장</p>")
                    if row["pages"]:
                        path = html.escape(f"{name}/{row['directory']}/comparison.jpg", quote=True)
                        output.append(f'<img src="{path}" alt="빈 구간에서 선택한 프레임" loading="lazy">')
                else:
                    output.append("<p>판서 페이지를 만들지 못했습니다.</p>")
                continue
            a, b = (row["metrics"][stage]["f1"] for stage in ("A", "B"))
            output.append(f"<p>A {a:.2%} · B {b:.2%} · {html.escape(row['reason'])} · "
                          f"판서 {row['pages']}장 · 선택 {row['selected']:.3f}초</p>")
            path = html.escape(f"{name}/{row['directory']}/comparison.jpg", quote=True)
            output.append('<p>왼쪽부터 A 원본, 마스크 표시, B 복원, 평가 참고 원본</p>'
                          f'<img src="{path}" alt="구간 비교 이미지" loading="lazy">')
        output.append("</section>")
    (root / "index.html").write_text("\n".join(output) + "\n</html>\n", encoding="utf-8")


if __name__ == "__main__":
    main()
