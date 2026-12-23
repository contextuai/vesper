/**
 * Governed Background Automations E2E Tests (`/automations`)
 */
import { test, expect } from "@playwright/test";

test.describe("Automations", () => {
  test("renders starter templates, creates/toggles/deletes manual routine, and switches tabs", async ({
    page,
  }) => {
    await page.goto("/automations");
    await page.waitForLoadState("networkidle");

    await expect(page.getByRole("heading", { name: "Automations", exact: true })).toBeVisible();
    await expect(page.getByText("Morning Local Docs Briefing")).toBeVisible();

    // Open dialog and create a Manual Read-Only routine
    await page.getByTestId("new-automation-btn").click();
    await page.getByPlaceholder("e.g., Morning Local Docs Briefing").fill("E2E Digest");
    await page
      .getByPlaceholder("Supports {date} and {folder_changes} placeholders...")
      .fill("Summarize status for {date}.");
    await page.getByRole("button", { name: "Create Automation" }).click();

    await expect(page.getByText("E2E Digest")).toBeVisible();

    // Toggle enable switch
    const toggle = page.getByRole("switch", { name: "Toggle E2E Digest" });
    await expect(toggle).toHaveAttribute("aria-checked", "true");
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-checked", "false");

    // Switch across tabs
    await page.getByRole("tab", { name: /Run Inbox/i }).click();
    await page.getByRole("tab", { name: /Approvals/i }).click();
    await expect(page.getByText("Approval queue is clear")).toBeVisible();

    // Return to Routines and delete the created routine
    await page.getByRole("tab", { name: /Routines/i }).click();
    await expect(page.getByText("E2E Digest")).toBeVisible();
    await page.locator('button[title="Delete automation"]').first().click();
    await expect(page.getByText("E2E Digest")).toHaveCount(0);
  });
});
