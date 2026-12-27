"""Render the six original validation targets with only the standard library."""

from pathlib import Path
from statistics import mean

from analyze import TARGETS, group, load


def goals():
    _, cap = load(Path("results/original"))
    for target in TARGETS:

        def metrics(mode, target=target):
            hits = [
                next(r for r in run if r["val_BPC"] <= target)
                for run in group(cap, mode)
            ]
            return [mean(r[key] for r in hits) for key in ("g", "seconds")]

        base = metrics("full")
        alt = metrics("adaptive")
        yield target, base, alt, [100 * (1 - x / y) for x, y in zip(alt, base)]


def chart(lang="en"):
    if lang not in {"ko", "en"}:
        raise ValueError(lang)

    def tr(en, ko):
        return ko if lang == "ko" else en

    title = tr(
        "Savings from adaptive widening vs. fixed width",
        "고정 폭 대비 적응형 확장의 절감률",
    )
    desc = tr(
        "Adaptive widening used fewer matrix FLOPs at all six targets. Only the 3.40 BPC run took less time.",
        "적응형은 여섯 목표에서 모두 행렬곱을 덜 썼다. 시간도 줄어든 목표는 3.40뿐이었다.",
    )
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 430" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{desc}</desc>',
        '<rect width="680" height="430" fill="#faf9f6"/>',
        '<g font-family="IBM Plex Sans KR, Noto Sans CJK KR, sans-serif" fill="#211e19">',
    ]

    def label(x, y, s, size=16, color="#211e19", anchor="start", weight=400):
        elements.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    def line(x1, y1, x2, y2, color):
        elements.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}"/>')

    green, red = "#11624c", "#a13b20"
    label(22, 34, title, 22, weight=700)
    label(22, 65, tr("Validation BPC", "목표 검증 BPC"), 16)
    label(350, 65, tr("■ Matrix FLOPs", "■ 행렬곱 연산량"), 16, green)
    label(515, 65, tr("■ Elapsed time", "■ 경과 시간"), 16, red)
    origin = 256
    scale = 4.65
    for tick in (-20, 0, 20, 40, 60):
        x = origin + scale * tick
        line(x, 80, x, 375, "#7b756e" if tick == 0 else "#dedbd4")
        label(x, 399, f"{tick}%", 15, "#5d5750", "middle")
    for i, (target, _, _, savings) in enumerate(goals()):
        y = 104 + 49 * i
        label(30, y + 6, f"{target:.2f}", 18, weight=600)
        for j, (num, color) in enumerate(zip(savings, (green, red))):
            end = origin + num * scale
            top = y - 16 + 18 * j
            elements.append(
                f'<rect x="{min(origin, end):.2f}" y="{top}" width="{abs(end - origin):.2f}" height="14" fill="{color}"/>'
            )
            label(
                end + (6 if num >= 0 else -6),
                top + 13,
                f"{num:+.1f}%",
                16,
                color,
                "start" if num >= 0 else "end",
                600,
            )
    label(
        22,
        422,
        tr(
            "Original runs, 3 seeds  ·  Negative values mean higher cost",
            "원실험 시드 3개 평균  ·  음수는 비용 증가",
        ),
        14,
        "#5d5750",
    )
    return "\n".join(elements + ["</g></svg>"])


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    Path("runs/targets.svg").write_text(chart(), encoding="utf8")
    Path("runs/targets.ko.svg").write_text(chart("ko"), encoding="utf8")
