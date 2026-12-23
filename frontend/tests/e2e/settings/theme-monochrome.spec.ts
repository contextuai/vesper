/**
 * Vesper Monochrome (Light & Dark) default theme & contrast verification.
 */
import { test, expect } from "@playwright/test";
import { SettingsPage } from "../fixtures/page-objects";

function parseRgb(color: string): [number, number, number] {
  const match = color.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
  if (!match) {
    throw new Error(`Unexpected CSS color format: ${color}`);
  }
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}

function relativeLuminance([r, g, b]: [number, number, number]): number {
  const toLinear = (c: number) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b);
}

function contrastRatio(fg: string, bg: string): number {
  const l1 = relativeLuminance(parseRgb(fg));
  const l2 = relativeLuminance(parseRgb(bg));
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

test.describe("Vesper Monochrome Theme (Light & Dark)", () => {
  test("defaults to monochrome-ink on fresh load", async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.removeItem("contextuai-color-theme-explicit");
      localStorage.removeItem("contextuai-color-theme");
      localStorage.removeItem("contextuai.edition.unlocked");
    });

    const settings = new SettingsPage(page);
    await settings.goto();

    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "monochrome-ink"
    );
  });

  test("maintains high contrast (>= 7:1) in both Light and Dark Monochrome and persists reload", async ({
    page,
  }) => {
    await page.addInitScript(() => {
      localStorage.removeItem("contextuai-color-theme-explicit");
      localStorage.removeItem("contextuai-color-theme");
      localStorage.removeItem("contextuai.edition.unlocked");
    });

    const settings = new SettingsPage(page);
    await settings.goto();
    await settings.switchTab("Appearance");

    // Verify Dark Monochrome
    await settings.themeButtons.filter({ hasText: "Dark" }).click();
    await expect(page.locator("html")).toHaveClass(/\bdark\b/);
    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "monochrome-ink"
    );

    const darkIconBox = settings.themeButtons
      .filter({ hasText: "Dark" })
      .locator("div")
      .first();
    const darkColors = await darkIconBox.evaluate((el) => {
      const style = getComputedStyle(el);
      return { color: style.color, bg: style.backgroundColor };
    });
    expect(darkColors.bg).not.toBe(darkColors.color);
    expect(contrastRatio(darkColors.color, darkColors.bg)).toBeGreaterThanOrEqual(7);

    // Confirm persistence across reload
    await page.reload();
    await page.waitForLoadState("networkidle");
    await expect(page.locator("html")).toHaveClass(/\bdark\b/);
    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "monochrome-ink"
    );

    // Verify Light Monochrome
    await settings.setTheme("Light");
    await expect(page.locator("html")).toHaveClass(/\blight\b/);
    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "monochrome-ink"
    );

    const lightIconBox = settings.themeButtons
      .filter({ hasText: "Light" })
      .locator("div")
      .first();
    const lightColors = await lightIconBox.evaluate((el) => {
      const style = getComputedStyle(el);
      return { color: style.color, bg: style.backgroundColor };
    });
    expect(lightColors.bg).not.toBe(lightColors.color);
    expect(contrastRatio(lightColors.color, lightColors.bg)).toBeGreaterThanOrEqual(7);
  });

  test("switches to Vesper Emerald and resets back to Monochrome default", async ({
    page,
  }) => {
    const settings = new SettingsPage(page);
    await settings.goto();

    await page.locator('button[title^="Theme:"]').click();
    await page.getByRole("button", { name: /Vesper Emerald/i }).click();
    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "sovereign-emerald"
    );

    await page.getByRole("button", { name: /Use default Vesper theme/i }).click();
    await expect(page.locator("html")).toHaveAttribute(
      "data-color-theme",
      "monochrome-ink"
    );
  });
});
