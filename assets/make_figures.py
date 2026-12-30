"""README에 쓰는 그림 세 장을 만든다.

    python assets/make_figures.py
    python assets/make_figures.py --instance prob_26.json --solution prob_26_solution.json

첫 줄은 결과 차트와 흐름도를, 둘째 줄은 배치 애니메이션까지 만든다. instance는
주최 측 데이터라 레포에 없다.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle


HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c9c9c9"
TEXT, SUBTEXT, LINE, PANEL = "#191919", "#666666", "#e5e5e5", "#f5f6f8"

# 100 px가 1 inch이므로 13 pt가 약 18 px이다.
SMALL, BODY, TITLE = 13.5, 15, 19

plt.rcParams.update(
    {
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "ogc2026",
        "figure.dpi": 100,
        "figure.facecolor": "#ffffff",
        "text.color": TEXT,
        "axes.edgecolor": LINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": SUBTEXT,
        "ytick.color": SUBTEXT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": SMALL,
    }
)


def save_svg(figure, name):
    figure.savefig(HERE / name, metadata={"Date": None})
    plt.close(figure)


def draw_results():
    with open(HERE.parent / "results/public40_60s.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    def cut(row):
        return 100 * (1 - float(row["final_objective"]) / float(row["first_objective"]))

    rows.sort(key=lambda row: -cut(row))
    figure, axis = plt.subplots(figsize=(12, 5.2))
    figure.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.14)
    positions = range(len(rows))
    values = [cut(row) for row in rows]
    axis.bar(positions, values, width=0.56, color=BLUE, zorder=2)
    for x, value in zip(positions, values, strict=True):
        axis.text(x, value + 1.1, f"{value:.0f}", ha="center", fontsize=SMALL)
    axis.set_xticks(
        list(positions),
        [row["instance"].removeprefix("prob_") for row in rows],
        fontsize=SMALL,
    )
    axis.set_xlim(-0.7, len(rows) - 0.3)
    axis.set_ylim(0, 57)
    axis.set_yticks([])
    axis.set_xlabel("공개 문제 번호", color=SUBTEXT, fontsize=SMALL, labelpad=8)
    figure.text(
        0.05, 0.93, "최종본이 첫 버전보다 줄인 목적함수 (%)", fontsize=TITLE, weight="bold"
    )
    figure.text(
        0.05,
        0.862,
        "공개 문제 40개, 제한 시간 60초, 자체 측정. 높을수록 좋다.",
        fontsize=SMALL,
        color=SUBTEXT,
    )
    save_svg(figure, "results.svg")


def draw_flow():
    figure, axis = plt.subplots(figsize=(12, 4.6))
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    axis.set(xlim=(0, 1200), ylim=(0, 460))
    axis.axis("off")

    def box(x, y, width, title, lines, core=False):
        height = 128
        axis.add_patch(
            Rectangle((x, y), width, height, color=BLUE if core else PANEL, linewidth=0)
        )
        ink = "#ffffff" if core else TEXT
        axis.text(
            x + 18, y + height - 32, title, color=ink, fontsize=BODY + 1,
            weight="bold", va="center",
        )
        axis.text(
            x + 18, y + 45, lines, color="#ffffff" if core else SUBTEXT,
            fontsize=SMALL, va="center", linespacing=1.45,
        )

    def arrow(start, end, bend=None):
        style = {"arrowstyle": "-|>", "mutation_scale": 16, "color": "#666666"}
        if bend is None:
            axis.add_patch(FancyArrowPatch(start, end, shrinkA=0, shrinkB=0, **style))
            return
        axis.plot([start[0], bend, bend], [start[1], start[1], end[1]], color="#666666", lw=1.2)
        axis.add_patch(
            FancyArrowPatch((bend, end[1]), end, shrinkA=0, shrinkB=0, **style)
        )

    box(16, 166, 212, "1. 안전한 해", "한 번에 블록 하나만\n두는 순차 일정")
    box(266, 166, 212, "2. 기준 해", "일정 1개, 작업이 긴\n문제는 4개 중 선택")
    box(556, 300, 252, "3A. 조합 탐색", "bay 배정과 순서 규칙\n최대 56가지를 시험", core=True)
    box(556, 32, 252, "3B. 진화형 순서 탐색", "늦은 블록을 앞당기고\n좋은 순서끼리 섞기", core=True)
    box(846, 300, 156, "4. 수리", "밀려난 블록을\n선호 bay로")
    box(1020, 166, 164, "5. 마무리", "작은 문제만\nCP-SAT 추가")
    arrow((228, 230), (264, 230))
    arrow((478, 230), (554, 364), bend=517)
    arrow((478, 230), (554, 96), bend=517)
    arrow((808, 364), (844, 364))
    axis.plot([1002, 1102], [364, 364], color="#666666", lw=1.2)
    arrow((1102, 364), (1102, 296))
    axis.plot([808, 1102], [96, 96], color="#666666", lw=1.2)
    arrow((1102, 96), (1102, 164))
    axis.text(500, 364, "그 밖의 경우", ha="right", fontsize=SMALL, color=SUBTEXT, va="center")
    axis.text(
        500, 96, "블록 150개 이상이고\n지연 비용이 75% 이상", ha="right",
        fontsize=SMALL, color=SUBTEXT, va="center", linespacing=1.4,
    )
    save_svg(figure, "flow.svg")


def read_schedule(problem, solution):
    """블록별 배치와 날짜를 한 dict로 모은다."""
    rows = {}
    for day, operations in solution["operations"].items():
        for operation in operations:
            row = rows.setdefault(operation["block_id"], {})
            if operation["type"] == "ENTRY":
                row.update(operation, entry=int(day))
            else:
                row["exit"] = int(day)
    for block_id, row in rows.items():
        block = problem["blocks"][block_id]
        row["due"] = block["due_date"]
        row["layers"] = [
            [(x + row["x"], y + row["y"]) for x, y in layer]
            for layer in block["shape"][row["orient_idx"]]["layers"]
        ]
    return sorted(rows.values(), key=lambda row: (row["bay_id"], row["entry"], row["exit"]))


def shared_palette():
    """배경에서 글자색과 블록색으로 가는 중간색을 모은 GIF 색표."""

    def ramp(start, end, steps):
        a, b = (matplotlib.colors.to_rgb(color) for color in (start, end))
        for step in range(steps + 1):
            yield tuple(round(255 * (x + (y - x) * step / steps)) for x, y in zip(a, b))

    colors = dict.fromkeys(
        color
        for start, end, steps in (
            ("#ffffff", TEXT, 12),
            ("#ffffff", SUBTEXT, 8),
            (PANEL, BLUE, 16),
            (PANEL, ORANGE, 16),
            ("#ffffff", LINE, 1),
            ("#ffffff", GRAY, 2),
        )
        for color in ramp(start, end, steps)
    )
    return [channel for color in colors for channel in color]


def draw_schedule(problem, solution, first_day):
    from PIL import Image

    rows = read_schedule(problem, solution)
    last_day = max(row["exit"] for row in rows)
    bays = problem["bays"]
    scale = 1130 / max(bay["width"] for bay in bays)
    heights = [bay["height"] * scale for bay in bays]
    total = 78 + sum(heights) + 34 * len(bays) + 364
    figure = plt.figure(figsize=(12, total / 100))

    def panel(left, top, width, height):
        return figure.add_axes(
            (left / 1200, 1 - (top + height) / total, width / 1200, height / total)
        )

    header = panel(0, 0, 1200, 70)
    header.set(xlim=(0, 1200), ylim=(0, 70))
    header.axis("off")
    clock = header.text(35, 32, "", fontsize=TITLE, weight="bold", va="center")
    for x, color, label in ((640, BLUE, "납기 안"), (790, ORANGE, "납기 지남"), (960, GRAY, "아직 진행 전")):
        header.add_patch(Rectangle((x, 22), 22, 20, color=color, linewidth=0))
        header.text(x + 32, 32, label, fontsize=BODY, va="center")

    top = 78
    bay_axes = []
    for index, (bay, height) in enumerate(zip(bays, heights, strict=True)):
        figure.text(35 / 1200, 1 - (top + 12) / total, f"Bay {index + 1}", fontsize=SMALL,
                    color=SUBTEXT, va="center")
        axis = panel(35, top + 26, bay["width"] * scale, height)
        axis.set(xlim=(0, bay["width"]), ylim=(0, bay["height"]), xticks=[], yticks=[])
        axis.set_facecolor(PANEL)
        for spine in axis.spines.values():
            spine.set_visible(False)
        bay_axes.append(axis)
        top += height + 34

    gantt = panel(35, top + 22, 1130, 300)
    gantt.set(xlim=(0, last_day), ylim=(len(rows), 0), yticks=[])
    gantt.set_xticks(range(0, last_day + 1, 10), [f"{day}일" for day in range(0, last_day + 1, 10)],
                     fontsize=SMALL)
    gantt.grid(axis="x", color=LINE, linewidth=1)
    gantt.set_axisbelow(True)
    figure.text(35 / 1200, 1 - (top + 8) / total, f"블록 {len(rows)}개의 체류 기간",
                fontsize=SMALL, color=SUBTEXT, va="center")

    frames = []
    for day in range(first_day, last_day):
        drawn = []
        present = [row for row in rows if row["entry"] <= day < row["exit"]]
        for row in present:
            color = ORANGE if day >= row["due"] else BLUE
            for layer in row["layers"]:
                patch = Polygon(layer, closed=True, facecolor=color, alpha=0.38,
                                edgecolor="#ffffff", linewidth=0.8)
                drawn.append(bay_axes[row["bay_id"]].add_patch(patch))
        for y, row in enumerate(rows):
            now = min(max(day + 0.5, row["entry"]), row["exit"])
            late = min(max(row["due"], row["entry"]), now)
            for start, end, color in (
                (row["entry"], late, BLUE),
                (late, now, ORANGE),
                (now, row["exit"], GRAY),
            ):
                if end > start:
                    drawn.append(gantt.add_patch(
                        Rectangle((start, y), end - start, 1, color=color, linewidth=0,
                                  antialiased=False)))
        drawn.append(gantt.axvline(day + 0.5, color=TEXT, linewidth=2))
        overdue = sum(day >= row["due"] for row in present)
        clock.set_text(f"{day}일째, 작업 중 {len(present)}개, 납기 지남 {overdue}개")
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=100)
        frames.append(Image.open(buffer).convert("RGB"))
        for artist in drawn:
            artist.remove()
    plt.close(figure)

    # 모든 frame이 같은 색표를 써야 색이 흔들리지 않고 파일도 작아진다.
    palette = Image.new("P", (1, 1))
    palette.putpalette(shared_palette())
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        HERE / "schedule.gif",
        save_all=True,
        append_images=indexed[1:],
        duration=[260] * (len(indexed) - 1) + [1500],
        loop=0,
        optimize=False,
    )


def main():
    parser = argparse.ArgumentParser(description="README 그림 생성")
    parser.add_argument("--instance", type=Path)
    parser.add_argument("--solution", type=Path)
    parser.add_argument("--first-day", type=int, default=8)
    args = parser.parse_args()
    draw_results()
    draw_flow()
    if args.instance and args.solution:
        draw_schedule(
            json.loads(args.instance.read_text(encoding="utf-8")),
            json.loads(args.solution.read_text(encoding="utf-8")),
            args.first_day,
        )


if __name__ == "__main__":
    main()
