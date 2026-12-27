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
    await expect(page.getByText("Morning Local Docs Briefing").first()).toBeVisible();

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

  test("supports code_task target type, diff_summary, deep link /code?task={id}, and Deferred (GPU Busy) badge", async ({
    page,
  }) => {
    const codeTaskId = "task-auto-e2e-1";
    let automationsStore = [
      {
        id: "auto-code-1",
        name: "Nightly Lint & Test Fix",
        description: "Runs Coding Agent on repo",
        prompt: "Fix lint warnings and run unit tests",
        model_id: "qwen2.5-coder:32b",
        knowledge_base_id: null,
        trigger_type: "manual",
        interval_minutes: 60,
        cron_expression: null,
        watch_folder_path: null,
        execution_policy: "ask_approval",
        output_save_path: null,
        target_type: "code_task",
        code_task_config: {
          workspace_root: "/Users/nagen/Projects/demo-repo",
          base_branch: "main",
          team: {
            orchestrator_model_id: "qwen2.5-coder:32b",
            orchestration_mode: "decomposed",
          },
        },
        max_tokens: 2048,
        timeout_seconds: 300,
        enabled: true,
        misfire_catchup: true,
        last_run_at: "2026-12-27T02:00:00Z",
        last_run_status: "awaiting_approval",
        next_run_at: null,
        run_count: 2,
      },
    ];

    const runsStore = [
      {
        id: "run-code-1",
        automation_id: "auto-code-1",
        automation_name: "Nightly Lint & Test Fix",
        status: "awaiting_approval",
        trigger_source: "manual",
        dry_run: false,
        model_id: "qwen2.5-coder:32b",
        output_text: "Updated src/api/rate_limit.ts and tests.",
        error_message: null,
        citations: [],
        folder_changes: [],
        proposed_artifact_path: null,
        artifact_written: false,
        code_task_id: codeTaskId,
        diff_summary: {
          file_count: 2,
          additions: 24,
          deletions: 5,
          has_changes: true,
        },
        dlp_redactions: 0,
        dlp_categories: [],
        prompt_tokens: 120,
        completion_tokens: 340,
        duration_ms: 4200,
        started_at: "2026-12-27T02:00:00Z",
        completed_at: "2026-12-27T02:00:04Z",
      },
      {
        id: "run-deferred-1",
        automation_id: "auto-code-1",
        automation_name: "Nightly Lint & Test Fix",
        status: "deferred",
        trigger_source: "cron",
        dry_run: false,
        model_id: "qwen2.5-coder:32b",
        output_text: "",
        error_message: "Deferred while interactive GPU chat stream is active.",
        citations: [],
        folder_changes: [],
        proposed_artifact_path: null,
        artifact_written: false,
        code_task_id: null,
        diff_summary: null,
        dlp_redactions: 0,
        dlp_categories: [],
        prompt_tokens: 0,
        completion_tokens: 0,
        duration_ms: 12,
        started_at: "2026-12-27T01:30:00Z",
        completed_at: "2026-12-27T01:30:00Z",
      },
    ];

    await page.route("**/api/v1/automations**", async (route) => {
      const url = route.request().url();
      const method = route.request().method();
      if (url.includes("/automations/runs")) {
        return route.fulfill({ json: { runs: runsStore } });
      }
      if (url.includes("/automations/templates")) {
        return route.fulfill({ json: { templates: [] } });
      }
      if (url.includes("/automations/scheduler/status")) {
        return route.fulfill({ json: { running: true, active_jobs: 1 } });
      }
      if (url.includes("/automations/tray-preference")) {
        return route.fulfill({ json: { keep_running_in_tray: true } });
      }
      if (method === "POST" && url.endsWith("/automations")) {
        const body = route.request().postDataJSON();
        const created = {
          id: `auto-${Date.now()}`,
          ...body,
          run_count: 0,
        };
        automationsStore = [created, ...automationsStore];
        return route.fulfill({ json: created });
      }
      return route.fulfill({
        json: {
          automations: automationsStore,
          pending_approvals: 1,
          policy_allowed: true,
        },
      });
    });

    await page.route("**/api/v1/code/**", async (route) => {
      const url = route.request().url();
      if (url.includes("/code/presets")) {
        return route.fulfill({ json: { presets: [] } });
      }
      if (url.includes("/code/runtime/status")) {
        return route.fulfill({
          json: {
            runtime_id: "opencode",
            display_name: "OpenCode Runtime",
            license: "MIT",
            installable: true,
            available: true,
            binary_path: "/usr/local/bin/opencode",
            tag: "v1.0.0",
            running: false,
            active_sessions: 0,
            active_task_ids: [],
            cache_dir: "/tmp/opencode",
            spec: { verified: true },
            last_error: null,
            policy_allowed: true,
          },
        });
      }
      const singleCodeTask = {
        id: codeTaskId,
        title: "Nightly Lint & Test Fix",
        prompt: "Fix lint warnings and run unit tests",
        workspace_root: "/Users/nagen/Projects/demo-repo",
        base_branch: "main",
        team: {
          orchestrator_model_id: "qwen2.5-coder:32b",
          orchestration_mode: "decomposed",
          sub_agents: [],
          auto_approve_plan: false,
          run_reviewer_pass: true,
        },
        orchestration_mode: "decomposed",
        timeout_seconds: 300,
        status: "ready_to_apply",
        subtasks: [],
        pending_permissions: [],
        permission_history: [],
        events: [],
        output_summary: "Done",
      };
      if (url.endsWith(`/code/tasks/${codeTaskId}/diff`)) {
        return route.fulfill({ json: { files: [], patch: "", has_changes: false } });
      }
      if (url.endsWith(`/code/tasks/${codeTaskId}`)) {
        return route.fulfill({ json: singleCodeTask });
      }
      if (url.includes("/code/tasks")) {
        return route.fulfill({
          json: {
            tasks: [singleCodeTask],
            policy_allowed: true,
          },
        });
      }
      return route.fulfill({ json: {} });
    });

    await page.goto("/automations");
    await page.waitForLoadState("networkidle");

    // Verify existing code_task routine badge
    await expect(page.getByText("Nightly Lint & Test Fix")).toBeVisible();
    await expect(page.locator("main").getByText("Coding Agent", { exact: true })).toBeVisible();

    // Open New Automation dialog and verify Coding Agent Task target_type option
    await page.getByTestId("new-automation-btn").click();
    const targetTypeSelect = page
      .locator("xpath=//label[normalize-space()='Target Type']/..//select")
      .first();
    await expect(targetTypeSelect).toBeVisible();
    await targetTypeSelect.selectOption("code_task");
    await expect(page.getByText("Coding Agent Configuration")).toBeVisible();
    await page.getByRole("button", { name: "Cancel" }).click();

    // Switch to Run Inbox and verify diff_summary, Deferred (GPU Busy), and deep link
    await page.getByRole("tab", { name: /Run Inbox/i }).click();
    await expect(page.getByText("Deferred (GPU Busy)")).toBeVisible();
    await expect(page.getByText("2 files")).toBeVisible();
    await expect(page.getByText("+24")).toBeVisible();
    await expect(page.getByText("-5")).toBeVisible();

    const deepLink = page.getByRole("link", { name: /Open in Coding Agent/i }).first();
    await expect(deepLink).toHaveAttribute("href", `/code?task=${codeTaskId}`);
    await deepLink.click();
    await page.waitForURL(`**/code?task=${codeTaskId}`);
    await expect(page.getByRole("heading", { name: "Nightly Lint & Test Fix" })).toBeVisible();
  });
});
