/**
 * Screenshot capture for website/marketing materials.
 * Run: npx playwright test tests/e2e/screenshots/capture-screenshots.spec.ts
 * Output: frontend/tests/e2e/screenshots/output/
 */
import { test, expect } from "@playwright/test";

const OUTPUT_DIR = "tests/e2e/screenshots/output";

test.describe("Website Screenshots", () => {
  test.beforeEach(async ({ page }) => {
    // Set consistent viewport for marketing screenshots
    await page.setViewportSize({ width: 1440, height: 900 });
  });

  test("01 — Chat page with conversation", async ({ page }) => {
    await page.goto("/");
    await page.waitForLoadState("networkidle");
    // Wait for sidebar and chat input to load
    await expect(page.locator('[placeholder*="message"], [placeholder*="Message"], textarea')).toBeVisible({ timeout: 10000 });
    await page.screenshot({ path: `${OUTPUT_DIR}/01-chat-empty.png`, fullPage: false });

    // Type a message to show the input area
    const input = page.locator('textarea, [contenteditable="true"], input[type="text"]').last();
    if (await input.isVisible()) {
      await input.fill("Analyze our Q1 marketing performance and suggest improvements for Q2");
    }
    await page.screenshot({ path: `${OUTPUT_DIR}/02-chat-typing.png`, fullPage: false });
  });

  test("02 — Personas & MCP page", async ({ page }) => {
    await page.goto("/personas");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(2000);
    await page.screenshot({ path: `${OUTPUT_DIR}/04-personas.png`, fullPage: false });
  });

  test("03 — Local Docs & RAG page", async ({ page }) => {
    await page.goto("/knowledge");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1000);
    await page.screenshot({ path: `${OUTPUT_DIR}/05-knowledge.png`, fullPage: false });
  });

  test("04 — Models Hub page", async ({ page }) => {
    await page.goto("/models");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1000);
    await page.screenshot({ path: `${OUTPUT_DIR}/06-models.png`, fullPage: false });
  });

  test("05 — Memory page", async ({ page }) => {
    await page.goto("/memory");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1000);
    await page.screenshot({ path: `${OUTPUT_DIR}/07-memory.png`, fullPage: false });
  });

  test("06 — Settings - AI Providers", async ({ page }) => {
    await page.goto("/settings");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1000);
    await page.screenshot({ path: `${OUTPUT_DIR}/08-settings-providers.png`, fullPage: false });
  });

  test("07 — Settings - Appearance (dark mode)", async ({ page }) => {
    await page.goto("/settings");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1000);

    // Navigate to Appearance tab
    const appearanceTab = page.getByText("Appearance");
    if (await appearanceTab.isVisible()) {
      await appearanceTab.click();
      await page.waitForTimeout(500);
    }
    await page.screenshot({ path: `${OUTPUT_DIR}/09-settings-appearance.png`, fullPage: false });
  });

  test("08 — Chat with model selector visible", async ({ page }) => {
    await page.goto("/");
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(2000);

    // Try to open model dropdown
    const modelBtn = page.locator('button:has-text("Model"), button:has-text("Gemma"), button:has-text("Qwen"), [aria-label*="model"]').first();
    if (await modelBtn.isVisible()) {
      await modelBtn.click();
      await page.waitForTimeout(300);
    }
    await page.screenshot({ path: `${OUTPUT_DIR}/11-chat-model-selector.png`, fullPage: false });
  });
});
