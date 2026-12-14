"""Render the fictional queue monitor used by the examples and benchmarks."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "examples/assets/monitor.png"
NAVY = "#12253e"
TEAL = "#00887c"
MUTED = "#526880"


def render():
    canvas = Image.new("RGB", (1920, 800), "#eef3f8")
    draw = ImageDraw.Draw(canvas)

    def box(bounds, color, radius=0):
        draw.rounded_rectangle(tuple(2 * n for n in bounds), radius=2 * radius, fill=color)

    def label(x, y, text, size, color=NAVY, bold=False):
        draw.text(
            (2 * x, 2 * y),
            text,
            font=ImageFont.load_default(size=2 * size),
            fill=color,
            anchor="lm",
            stroke_width=int(bold),
        )

    box((0, 0, 960, 82), NAVY)
    for i, h in enumerate([14, 30, 22]):
        box((32 + i * 11, 56 - h, 39 + i * 11, 56), "#60e1cd", 3)
    label(82, 41, "Queue Monitor", 28, "white", True)
    label(699, 41, "Region", 17, "#a9bdd6")
    label(772, 41, "ap-northeast", 23, "white", True)

    box((28, 108, 932, 182), "#ffebce", 12)
    box((46, 125, 180, 165), "#993b0b", 7)
    label(63, 145, "WARNING", 19, "white", True)
    label(201, 145, "Queue latency high", 24, "#783407", True)

    for x, end, title in [(28, 269, "Pending Jobs"), (289, 530, "Active Workers"), (550, 932, "Queue latency")]:
        box((x, 206, end, 374), "white", 14)
        label(x + 24, 242, title, 21, MUTED)
    label(52, 308, "142", 58, NAVY, True)
    label(313, 308, "8", 58, NAVY, True)
    label(361, 313, "/ 12", 32, MUTED)
    label(812, 242, "Last hour", 17, MUTED)
    points = [
        (1148 + 33 * i, 696 - 2 * v)
        for i, v in enumerate([8, 12, 9, 14, 19, 16, 23, 20, 28, 35, 29, 32, 48, 39, 43, 56, 48, 52, 66, 61, 72])
    ]
    draw.polygon([(1148, 696), *points, (1808, 696)], fill="#dbf6ef")
    draw.line(points, TEAL, width=7, joint="curve")
    draw.ellipse((1797, 541, 1819, 563), fill=TEAL)
    return canvas.resize((960, 400), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    render().save(OUTPUT)
