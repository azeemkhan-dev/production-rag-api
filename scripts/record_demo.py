"""Record docs/demo.gif from a running server: `python scripts/record_demo.py`.

Needs the `demo` extra and an installed Chrome. Times in the recording are real.
"""

from __future__ import annotations

import io
import itertools
import time

from PIL import Image
from playwright.sync_api import Page, sync_playwright

URL = "http://127.0.0.1:8000/"
SIZE = {"width": 1120, "height": 700}


class Recorder:
    def __init__(self, page: Page) -> None:
        self.page = page
        self.frames: list[tuple[float, bytes]] = []

    def hold(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while True:
            self.frames.append((time.monotonic(), self.page.screenshot(type="png")))
            if time.monotonic() >= end:
                return

    def save(self, path: str) -> None:
        times = [t for t, _ in self.frames]
        lengths = [b - a for a, b in itertools.pairwise(times)] + [1.5]
        images: list[Image.Image] = []
        durations: list[int] = []
        last = b""
        for (_, png), length in zip(self.frames, lengths, strict=True):
            if png == last:
                durations[-1] += round(length * 1000)
                continue
            last = png
            image = Image.open(io.BytesIO(png)).convert("RGB")
            images.append(image.quantize(colors=64, dither=Image.Dither.NONE))
            durations.append(round(length * 1000))
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True
        )
        print(f"{path}: {len(images)} frames, {sum(durations) / 1000:.0f} s")


def ask(recorder: Recorder, question: str) -> None:
    page = recorder.page
    page.fill("#q", "")
    for start in range(0, len(question), 4):
        page.type("#q", question[start : start + 4])
        recorder.hold(0)
    page.keyboard.press("Enter")
    recorder.hold(0.3)
    while not page.locator("#sources li").count():
        recorder.hold(0)
    recorder.hold(2.5)


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": SIZE["width"], "height": SIZE["height"]})
        page.goto(URL)
        page.wait_for_selector("#sources li")
        recorder = Recorder(page)
        recorder.hold(1.5)
        ask(recorder, "What role does edge computing play in network resilience?")
        page.hover(".cite")
        recorder.hold(1.8)
        page.click(".cite")
        recorder.hold(1.5)
        ask(recorder, "What role does edge computing play in network resilience?")
        ask(recorder, "What cultural challenges may ToyBox face in Middle Eastern markets?")
        page.click("#how summary")
        recorder.hold(3)
        recorder.save("docs/demo.gif")
        browser.close()


if __name__ == "__main__":
    main()
