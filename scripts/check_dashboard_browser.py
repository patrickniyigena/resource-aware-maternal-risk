"""Verify a running local dashboard and capture synthetic-demo screenshots.

Start Streamlit separately, then run with optional requirements-browser.txt.
Uses an isolated headless Edge profile; never opens a personal browser session.
"""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

from maternal_risk.data import ROOT


def _choose(page: Page, label: str, value: str) -> None:
    page.get_by_label(label, exact=True).click()
    page.get_by_role("option", name=value, exact=True).click()


def _capture(page: Page, output: Path, name: str) -> None:
    expect(page.locator('[data-testid="stException"]')).to_have_count(0)
    expect(
        page.get_by_role("button", name="Stop", exact=True)
    ).not_to_be_visible()
    expect(page.locator('[data-stale="true"]')).to_have_count(0)
    expect(page.locator('[data-testid="stSkeleton"]')).to_have_count(0)
    page.wait_for_function(
        "Array.from(document.images).every("
        "i => i.complete && i.naturalWidth > 0)"
    )
    # Allow chart canvases to paint after hydration.
    page.wait_for_timeout(500)
    page.screenshot(path=str(output / f"{name}.png"), full_page=True)


def main() -> None:
    """Exercise actual inference, research views, and a narrow viewport."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8507")
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    output = ROOT / "results/figures/dashboard"
    output.mkdir(parents=True, exist_ok=True)
    expect.set_options(timeout=30000)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=args.channel, headless=True
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1800})
        page.goto(args.url)
        page.get_by_role("button", name="Predict synthetic example").click()
        expect(
            page.get_by_text("Model probabilities:", exact=False)
        ).to_be_visible()
        _capture(page, output, "inference")
        page.get_by_text("Results", exact=True).click()
        expect(
            page.get_by_text("Final held-out performance", exact=True)
        ).to_be_visible()
        expect(page.locator('[data-testid="stImage"]')).to_have_count(1)
        _capture(page, output, "results")
        _choose(page, "Evidence view", "Calibration")
        expect(
            page.get_by_text("Held-out reliability: high risk versus rest")
        ).to_be_visible()
        _capture(page, output, "calibration")
        _choose(page, "Evidence view", "Development missingness")
        expect(
            page.get_by_text(
                "Development missingness (five development folds)"
            )
        ).to_be_visible()
        _capture(page, output, "missingness")
        page.get_by_text("Interpretation", exact=True).click()
        expect(
            page.get_by_text("Model interpretation", exact=True)
        ).to_be_visible()
        expect(page.locator('[data-testid="stDataFrame"]')).to_have_count(2)
        _capture(page, output, "interpretation")
        page.get_by_text("How to use", exact=True).click()
        expect(
            page.get_by_text("A synthetic walkthrough", exact=True)
        ).to_be_visible()
        _capture(page, output, "guide")
        page.get_by_text("Inference", exact=True).click()
        page = browser.new_page(viewport={"width": 390, "height": 1100})
        page.goto(args.url)
        expect(
            page.get_by_role("button", name="Predict synthetic example")
        ).to_be_visible()
        _capture(page, output, "mobile")
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        checks = {
            "browser": browser.version,
            "desktop": "1440x1800",
            "mobile": "390x1100",
            "inference": "actual frozen model",
            "screenshots": sorted(p.name for p in output.glob("*.png")),
            "horizontal_page_overflow": False,
        }
        browser.close()
    (output / "verification.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
