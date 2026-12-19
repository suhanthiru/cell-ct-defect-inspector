"""Optional Chromium check and evidence capture, against a running demo server."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def verify(url: str, chromium: str | None, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        expect(page.locator("#decision")).to_have_text("Defect indications")
        expect(page.locator("#measurement")).to_contain_text("Equivalent outer diameter")
        page.locator("#source-image").evaluate("(img) => img.decode()")
        page.locator("#overlay-image").evaluate("(img) => img.decode()")
        page.screenshot(path=output / "demo-defective.png", full_page=True)
        first = page.get_by_role("button", name="Indication 1", exact=False)
        first.click()
        expect(page.locator("#axis")).to_have_value("axial")
        page.locator("#axis").select_option("sagittal")
        expect(page.locator("#source-image")).to_have_attribute(
            "src", "/api/cases/defective/slice/sagittal/28?layer=scan&method=unet"
        )
        page.locator("#overlay").select_option("truth")
        expect(page.locator("#overlay-image")).to_have_attribute(
            "src", "/api/cases/defective/slice/sagittal/28?layer=truth&method=unet"
        )
        page.locator("#axis").select_option("axial")
        page.locator("#overlay").select_option("prediction")
        page.locator("#fixture").select_option("poor")
        expect(page.locator("#decision")).to_have_text("Review acquisition")
        expect(page.locator("#measurement-note")).to_be_visible()
        expect(page.locator("#indications")).to_be_empty()
        page.locator("#source-image").evaluate("(img) => img.decode()")
        page.locator("#overlay-image").evaluate("(img) => img.decode()")
        page.screenshot(path=output / "demo-review.png", full_page=True)
        page.locator("#fixture").select_option("healthy")
        expect(page.locator("#reference")).to_have_text("Synthetic reference has 0 defined defects.")
        expect(page.locator("#decision")).to_have_text("No indications")
        page.locator("#method").select_option("classical-recall")
        expect(page.locator("#source-image")).to_have_attribute(
            "src", re.compile(r"/api/cases/healthy/slice/axial/\d+\?layer=scan&method=classical-recall"),
        )
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        browser.close()
    print("Verified desktop and mobile layouts, fixture selection, slice navigation, overlays, and quality hold.")


def verify_projection(url: str, chromium: str | None, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle")
        expect(page.locator("#fixture")).to_have_value("projection")
        expect(page.locator("#quality")).to_contain_text("views · FBP")
        expect(page.locator("#measurement")).to_contain_text("Calibrated Ø half-width")
        expect(page.locator("#measurement-note")).to_be_hidden()
        page.locator("#source-image").evaluate("(img) => img.decode()")
        page.locator("#overlay-image").evaluate("(img) => img.decode()")
        page.screenshot(path=output / "projection-inspection.png", full_page=True)
        page.locator("#method").select_option("legacy-unet")
        expect(page.locator("#overlay-image")).to_have_attribute(
            "src", re.compile(r"/api/cases/projection/slice/axial/\d+\?layer=prediction&method=legacy-unet"),
        )
        page.locator("#fixture").select_option("projection-poor")
        expect(page.locator("#decision")).to_have_text("Review acquisition")
        expect(page.locator("#measurement-note")).to_be_visible()
        expect(page.locator("#indications")).to_be_empty()
        page.locator("#source-image").evaluate("(img) => img.decode()")
        page.locator("#overlay-image").evaluate("(img) => img.decode()")
        page.screenshot(path=output / "projection-quality-hold.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()
    print("Projection review workflow verified with a detector switch, calibrated dimensions and a low-dose quality hold.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--chromium")
    parser.add_argument("--output", type=Path, default=Path("evidence/study"))
    parser.add_argument("--projection", action="store_true")
    args = parser.parse_args()
    (verify_projection if args.projection else verify)(args.url, args.chromium, args.output)
