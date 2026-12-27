/**
 * Vesper Coding Agent (`/code`) E2E Tests
 *
 * Covers:
 * - Sidebar & Cmd/Ctrl+K Command Palette navigation to /code
 * - Monochrome Light (Paper & Ink) & Dark (Obsidian & Chalk) contrast assertions
 * - Runtime status banner, mocked SSE install progress, Enterprise allow_code_agent=false lock
 * - Team Builder preset switching, custom sub-agent model assignment, read-only locking, readiness badges
 * - Step-by-Step Plan (decomposed) end-to-end flow: edit -> Approve & Execute Plan -> SSE + Allow Once -> Diff Viewer -> Apply / Discard
 * - Promote to Automation & /automations verification (code_task, diff_summary, deep link, Deferred (GPU Busy))
 * - Settings -> Enterprise Policy Coding Agent Policy toggles & Allowed Workspace Roots
 * - Light & Dark screenshots captured to scratch/screenshots/
 */
import fs from "node:fs";
import path from "node:path";
import { test, expect, type Page, type Route } from "@playwright/test";

const SCREENSHOT_DIR =
  "/Users/nagen/.gemini/antigravity/brain/e5b0f146-d2dc-4099-ba06-ec1ba4a60471/scratch/screenshots";

function ensureScreenshotDir() {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

function parseRgb(color: string): [number, number, number] {
  const match = color.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
  if (!match) throw new Error(`Unexpected CSS color format: ${color}`);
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
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

async function setThemeMode(page: Page, mode: "light" | "dark") {
  await page.evaluate((m) => {
    localStorage.setItem("contextuai-solo-theme", m);
    localStorage.removeItem("contextuai-color-theme-explicit");
    localStorage.setItem("contextuai-color-theme", "monochrome-ink");
    const root = document.documentElement;
    root.classList.remove("light", "dark");
    root.classList.add(m);
    root.setAttribute("data-color-theme", "monochrome-ink");
  }, mode);
  await page.waitForTimeout(150);
}

const MOCK_MODELS = [
  {
    id: "qwen2.5-coder:32b",
    name: "Qwen 2.5 Coder 32B",
    provider: "local",
    is_cloud: false,
    parameter_size: "32B",
    context_window: 32768,
    supports_tools: true,
    fit: { status: "Fits GPU" },
    readiness: { tier: "optimal", label: "Ready" },
  },
  {
    id: "llama3.2:3b",
    name: "Llama 3.2 3B",
    provider: "local",
    is_cloud: false,
    parameter_size: "3B",
    context_window: 8192,
    supports_tools: false,
    fit: { status: "Small Context" },
    readiness: { tier: "caution", label: "Warning" },
  },
  {
    id: "tiny-model:1b",
    name: "Tiny Model 1B",
    provider: "local",
    is_cloud: false,
    parameter_size: "1B",
    context_window: 2048,
    supports_tools: false,
    fit: { status: "Too Small" },
    readiness: { tier: "not_recommended", label: "Blocked" },
  },
  {
    id: "claude-sonnet-4",
    name: "Claude Sonnet 4",
    provider: "anthropic",
    is_cloud: true,
    parameter_size: null,
    context_window: 200000,
    supports_tools: true,
    fit: null,
    readiness: { tier: "optimal", label: "Ready" },
  },
];

const MOCK_PRESETS = [
  {
    id: "preset-solo-coder",
    name: "Solo Coder",
    description: "Single coder agent with reviewer pass",
    team: {
      orchestrator_model_id: "qwen2.5-coder:32b",
      orchestration_mode: "delegated",
      sub_agents: [
        {
          id: "coder-1",
          name: "Coder",
          role: "coder",
          model_id: "qwen2.5-coder:32b",
          description: "Implements changes",
          system_prompt: "Implement cleanly.",
          allow_edit: true,
          allow_shell: true,
        },
      ],
      auto_approve_plan: false,
      run_reviewer_pass: true,
    },
  },
  {
    id: "preset-full-squad",
    name: "Full Engineering Squad",
    description: "Coder, Tester, Reviewer, and Researcher",
    team: {
      orchestrator_model_id: "qwen2.5-coder:32b",
      orchestration_mode: "decomposed",
      sub_agents: [
        {
          id: "coder-1",
          name: "Lead Coder",
          role: "coder",
          model_id: "qwen2.5-coder:32b",
          description: "Writes code",
          system_prompt: "Write clean code.",
          allow_edit: true,
          allow_shell: true,
        },
        {
          id: "reviewer-1",
          name: "Security Reviewer",
          role: "reviewer",
          model_id: "claude-sonnet-4",
          description: "Reviews diffs read-only",
          system_prompt: "Review diffs.",
          allow_edit: false,
          allow_shell: false,
        },
        {
          id: "researcher-1",
          name: "Codebase Researcher",
          role: "researcher",
          model_id: "qwen2.5-coder:32b",
          description: "Explores symbols read-only",
          system_prompt: "Explore repo.",
          allow_edit: false,
          allow_shell: false,
        },
      ],
      auto_approve_plan: false,
      run_reviewer_pass: true,
    },
  },
];

function sseResponse(events: Array<Record<string, unknown>>): string {
  return events.map((ev) => `data: ${JSON.stringify(ev)}\n\n`).join("");
}

test.describe("Coding Agent (/code) E2E", () => {
  test("navigation via Sidebar and Cmd/Ctrl+K Command Palette + Monochrome Light/Dark contrast", async ({
    page,
  }) => {
    await page.route("**/api/v1/code/**", async (route) => {
      const url = route.request().url();
      if (url.includes("/runtime/status")) {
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
      if (url.includes("/code/models")) return route.fulfill({ json: { models: MOCK_MODELS } });
      if (url.includes("/code/presets")) return route.fulfill({ json: { presets: MOCK_PRESETS } });
      if (url.includes("/code/tasks")) {
        return route.fulfill({ json: { tasks: [], policy_allowed: true } });
      }
      return route.fulfill({ json: {} });
    });

    await page.goto("/");
    await page.waitForLoadState("networkidle");

    // 1. Sidebar navigation
    const codingLink = page.locator("aside nav a", { hasText: "Coding Agent" });
    await expect(codingLink).toBeVisible();
    await codingLink.click();
    await page.waitForURL("**/code");
    await expect(page.getByRole("heading", { name: "Coding Agent", exact: true })).toBeVisible();

    // 2. Navigate away then use Cmd/Ctrl+K Command Palette
    await page.locator("aside nav a", { hasText: "Settings" }).click();
    await page.waitForURL("**/settings**");
    await page.keyboard.press(process.platform === "darwin" ? "Meta+k" : "Control+k");
    const paletteInput = page.getByPlaceholder(/Jump to surface/i);
    await expect(paletteInput).toBeVisible();
    await paletteInput.fill("Go to Coding Agent");
    await page.getByText("Go to Coding Agent").first().click();
    await page.waitForURL("**/code");
    await expect(page.getByRole("heading", { name: "Coding Agent", exact: true })).toBeVisible();

    // 3. Monochrome Light (Paper & Ink) & Dark (Obsidian & Chalk) contrast assertions
    for (const mode of ["light", "dark"] as const) {
      await setThemeMode(page, mode);
      await expect(page.locator("html")).toHaveAttribute("data-color-theme", "monochrome-ink");
      await expect(page.locator("html")).toHaveClass(new RegExp(`\\b${mode}\\b`));

      const launchBtn = page.getByRole("button", { name: /Launch Coding Task/i });
      await expect(launchBtn).toBeVisible();
      const btnInfo = await launchBtn.evaluate((el) => {
        const style = getComputedStyle(el);
        return {
          className: el.className,
          color: style.color,
          bg: style.backgroundColor,
        };
      });

      expect(btnInfo.className).toContain("text-on-primary");
      expect(btnInfo.className).not.toContain("text-white");
      expect(btnInfo.className).not.toMatch(/\bbg-emerald-/);
      expect(contrastRatio(btnInfo.color, btnInfo.bg)).toBeGreaterThanOrEqual(7);
    }
  });

  test("runtime banner, mocked SSE install progress, and Enterprise allow_code_agent=false lock", async ({
    page,
  }) => {
    let runtimeAvailable = false;
    let policyAllowed = true;

    await page.route("**/api/v1/code/**", async (route: Route) => {
      const url = route.request().url();
      const method = route.request().method();

      if (url.includes("/runtime/status")) {
        return route.fulfill({
          json: {
            runtime_id: "opencode",
            display_name: "OpenCode Runtime",
            license: "MIT",
            installable: true,
            available: runtimeAvailable,
            binary_path: runtimeAvailable ? "/Users/nagen/.vesper/bin/opencode" : null,
            tag: "v1.2.0",
            running: false,
            active_sessions: 0,
            active_task_ids: [],
            cache_dir: "/tmp/opencode",
            spec: runtimeAvailable ? { sha256: "abc123", verified: true } : null,
            last_error: null,
            policy_allowed: policyAllowed,
          },
        });
      }

      if (url.includes("/runtime/install") && method === "POST") {
        runtimeAvailable = true;
        return route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body: sseResponse([
            { status: "downloading", filename: "opencode-darwin-arm64.tar.gz", percent: 45, detail: "Fetching release binary..." },
            { status: "verifying", filename: "opencode-darwin-arm64.tar.gz", percent: 85, detail: "Verifying SHA-256 checksum..." },
            { status: "done", percent: 100, binary_path: "/Users/nagen/.vesper/bin/opencode" },
          ]),
        });
      }

      if (url.includes("/code/models")) return route.fulfill({ json: { models: MOCK_MODELS } });
      if (url.includes("/code/presets")) return route.fulfill({ json: { presets: MOCK_PRESETS } });
      if (url.includes("/code/tasks")) {
        return route.fulfill({ json: { tasks: [], policy_allowed: policyAllowed } });
      }
      return route.fulfill({ json: {} });
    });

    await page.goto("/code");
    await page.waitForLoadState("networkidle");

    await expect(page.getByText("Not Installed")).toBeVisible();
    const installBtn = page.getByRole("button", { name: /Install OpenCode/i });
    await expect(installBtn).toBeVisible();
    await installBtn.click();

    await expect(page.getByText("Ready", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("SHA-256 Verified")).toBeVisible();

    // Flip enterprise policy to allow_code_agent: false and refresh
    policyAllowed = false;
    await page.getByRole("button", { name: "Refresh" }).click();
    await expect(page.getByText("Coding Agent Disabled by Enterprise Policy")).toBeVisible();
    await expect(page.getByText("Policy Blocked")).toBeVisible();
    await expect(page.getByRole("button", { name: /Launch Coding Task/i })).toBeDisabled();
  });

  test("Team Builder presets, custom model assignment, read-only locks, readiness badges, and Team Builder screenshots", async ({
    page,
  }) => {
    ensureScreenshotDir();

    await page.route("**/api/v1/code/**", async (route) => {
      const url = route.request().url();
      if (url.includes("/runtime/status")) {
        return route.fulfill({
          json: {
            runtime_id: "opencode",
            display_name: "OpenCode Runtime",
            license: "MIT",
            installable: true,
            available: true,
            binary_path: "/Users/nagen/.vesper/bin/opencode",
            tag: "v1.2.0",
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
      if (url.includes("/code/models")) return route.fulfill({ json: { models: MOCK_MODELS } });
      if (url.includes("/code/presets")) return route.fulfill({ json: { presets: MOCK_PRESETS } });
      if (url.includes("/code/tasks")) {
        return route.fulfill({ json: { tasks: [], policy_allowed: true } });
      }
      return route.fulfill({ json: {} });
    });

    await page.goto("/code");
    await page.waitForLoadState("networkidle");

    // Switch to Full Engineering Squad preset
    await page.getByRole("button", { name: "Full Engineering Squad" }).click();
    await expect(page.locator('input[value="Lead Coder"]')).toBeVisible();
    await expect(page.locator('input[value="Security Reviewer"]')).toBeVisible();
    await expect(page.locator('input[value="Codebase Researcher"]')).toBeVisible();

    // Verify Read-Only locks on reviewer & researcher
    await expect(page.getByText("Reviewer agents are locked read-only.")).toBeVisible();
    await expect(page.getByText("Researcher agents are locked read-only.")).toBeVisible();
    await expect(
      page.getByRole("switch", { name: "Allow file edits for Security Reviewer" })
    ).toBeDisabled();
    await expect(
      page.getByRole("switch", { name: "Allow shell commands for Codebase Researcher" })
    ).toBeDisabled();

    // Verify readiness badges: Ready -> Warning -> Blocked
    await expect(page.getByText("Ready", { exact: true }).first()).toBeVisible();

    const orchestratorSelect = page
      .locator("xpath=//label[normalize-space()='Orchestrator Model']/..//select")
      .first();
    await orchestratorSelect.selectOption("llama3.2:3b");
    await expect(page.getByText("Warning", { exact: true }).first()).toBeVisible();

    await orchestratorSelect.selectOption("tiny-model:1b");
    await expect(page.getByText("Blocked", { exact: true }).first()).toBeVisible();

    // Restore Ready model for clean screenshot
    await orchestratorSelect.selectOption("qwen2.5-coder:32b");
    await page.getByPlaceholder(/Add rate limiting middleware/i).fill("Add rate limiting middleware");

    await setThemeMode(page, "light");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-team-builder-light.png"),
      fullPage: true,
    });
    await setThemeMode(page, "dark");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-team-builder-dark.png"),
      fullPage: true,
    });
  });

  test("Step-by-Step Plan (decomposed) end-to-end flow: plan edit -> approve -> SSE & Allow Once -> Diff Viewer -> Apply/Discard & Promote", async ({
    page,
  }) => {
    ensureScreenshotDir();

    const taskId = "task-decomposed-1";
    let taskState: Record<string, unknown> | null = null;
    let promotedAutomation: Record<string, unknown> | null = null;

    const initialSubtasks = [
      {
        id: "st-1",
        title: "Create rate limiter middleware",
        description: "Implement token bucket limiter in src/middleware/rateLimit.ts",
        assigned_agent_id: "coder-1",
        assigned_model_id: "qwen2.5-coder:32b",
        status: "pending",
        output_summary: "",
      },
      {
        id: "st-2",
        title: "Add unit tests",
        description: "Add vitest coverage for burst and steady state",
        assigned_agent_id: "coder-1",
        assigned_model_id: "qwen2.5-coder:32b",
        status: "pending",
        output_summary: "",
      },
    ];

    const permissionItem = {
      id: "perm-1",
      permission: "shell",
      patterns: ["npm test -- src/middleware/rateLimit.test.ts"],
      metadata: { cwd: "/Users/nagen/Projects/demo-repo/.worktrees/task-decomposed-1" },
      title: "Run unit test suite in worktree",
    };

    const diffPayload = {
      has_changes: true,
      files: [
        { path: "src/middleware/rateLimit.ts", status: "added", additions: 42, deletions: 0 },
        { path: "src/middleware/rateLimit.test.ts", status: "added", additions: 28, deletions: 0 },
      ],
      patch: [
        "diff --git a/src/middleware/rateLimit.ts b/src/middleware/rateLimit.ts",
        "@@ -0,0 +1,4 @@",
        "+export function createRateLimiter(limit: number) {",
        "+  return { limit, remaining: limit };",
        "+}",
        "-// removed legacy stub",
      ].join("\n"),
    };

    await page.route("**/api/v1/code/**", async (route: Route) => {
      const url = route.request().url();
      const method = route.request().method();

      if (url.includes("/runtime/status")) {
        return route.fulfill({
          json: {
            runtime_id: "opencode",
            display_name: "OpenCode Runtime",
            license: "MIT",
            installable: true,
            available: true,
            binary_path: "/Users/nagen/.vesper/bin/opencode",
            tag: "v1.2.0",
            running: true,
            active_sessions: 1,
            active_task_ids: [taskId],
            cache_dir: "/tmp/opencode",
            spec: { verified: true },
            last_error: null,
            policy_allowed: true,
          },
        });
      }
      if (url.includes("/code/models")) return route.fulfill({ json: { models: MOCK_MODELS } });
      if (url.includes("/code/presets")) return route.fulfill({ json: { presets: MOCK_PRESETS } });

      if (url.endsWith("/code/tasks") && method === "POST") {
        const body = route.request().postDataJSON();
        taskState = {
          id: taskId,
          title: body.title,
          prompt: body.prompt,
          workspace_root: body.workspace_root,
          base_branch: body.base_branch || "main",
          branch_name: "vesper/rate-limiter",
          worktree_path: `${body.workspace_root}/.worktrees/${taskId}`,
          team: body.team,
          orchestration_mode: "decomposed",
          timeout_seconds: 300,
          status: "awaiting_plan_approval",
          subtasks: initialSubtasks,
          pending_permissions: [],
          permission_history: [],
          events: [{ type: "plan_generated", message: "Generated 2-step execution plan." }],
          output_summary: "",
        };
        return route.fulfill({ json: taskState });
      }

      if (url.includes(`/code/tasks/${taskId}/plan/approve`) && method === "POST") {
        const body = route.request().postDataJSON();
        taskState = {
          ...(taskState as Record<string, unknown>),
          status: "awaiting_permission",
          subtasks: (body.subtasks ?? initialSubtasks).map((s: Record<string, unknown>, i: number) => ({
            ...s,
            status: i === 0 ? "completed" : "running",
          })),
          pending_permissions: [permissionItem],
          events: [
            { type: "plan_approved", message: "Plan approved. Executing Step 1..." },
            { type: "permission_requested", permission: permissionItem },
          ],
        };
        return route.fulfill({ json: taskState });
      }

      if (url.includes(`/code/tasks/${taskId}/stream`)) {
        const status = (taskState as { status?: string } | null)?.status;
        if (status === "awaiting_plan_approval") {
          return route.fulfill({
            status: 200,
            contentType: "text/event-stream",
            body: sseResponse([
              { type: "snapshot", status: "awaiting_plan_approval", subtasks: initialSubtasks },
            ]),
          });
        }
        if (status === "awaiting_permission") {
          return route.fulfill({
            status: 200,
            contentType: "text/event-stream",
            body: sseResponse([
              { type: "permission_requested", permission: permissionItem, status: "awaiting_permission" },
            ]),
          });
        }
        return route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body: sseResponse([{ type: "snapshot", status: status ?? "ready_to_apply" }]),
        });
      }

      if (url.includes(`/code/tasks/${taskId}/permissions/perm-1`) && method === "POST") {
        taskState = {
          ...(taskState as Record<string, unknown>),
          status: "ready_to_apply",
          pending_permissions: [],
          subtasks: initialSubtasks.map((s) => ({
            ...s,
            status: "completed",
            output_summary: "Passed all checks.",
          })),
          review_summary: "Reviewed 2 new files. Clean token-bucket implementation with passing unit tests.",
          diff_summary: { file_count: 2, additions: 70, deletions: 0, has_changes: true },
          events: [
            { type: "permission_resolved", permission_id: "perm-1", decision: "allow" },
            { type: "task_completed", message: "All steps completed. Ready for diff review." },
          ],
        };
        return route.fulfill({ json: taskState });
      }

      if (url.includes(`/code/tasks/${taskId}/diff`)) {
        return route.fulfill({ json: diffPayload });
      }

      if (url.includes(`/code/tasks/${taskId}/apply`) && method === "POST") {
        taskState = {
          ...(taskState as Record<string, unknown>),
          status: "applied",
          applied_commit_sha: "a1b2c3d4e5f6",
        };
        return route.fulfill({ json: { task: taskState, apply_result: { ok: true } } });
      }

      if (url.includes(`/code/tasks/${taskId}/discard`) && method === "POST") {
        taskState = {
          ...(taskState as Record<string, unknown>),
          status: "discarded",
        };
        return route.fulfill({ json: taskState });
      }

      if (url.includes(`/code/tasks/${taskId}/promote-automation`) && method === "POST") {
        const body = route.request().postDataJSON();
        promotedAutomation = {
          id: "auto-promoted-1",
          name: body.name,
          description: body.description,
          prompt: "Implement rate limiting middleware",
          model_id: "qwen2.5-coder:32b",
          trigger_type: body.trigger_type,
          execution_policy: body.execution_policy,
          target_type: "code_task",
          code_task_config: {
            workspace_root: "/Users/nagen/Projects/demo-repo",
            base_branch: "main",
          },
          max_tokens: 2048,
          timeout_seconds: 300,
          enabled: true,
          misfire_catchup: true,
          run_count: 1,
        };
        return route.fulfill({ json: promotedAutomation });
      }

      if (url.includes(`/code/tasks/${taskId}`) && method === "GET") {
        return route.fulfill({ json: taskState ?? {} });
      }

      if (url.includes("/code/tasks")) {
        return route.fulfill({
          json: { tasks: taskState ? [taskState] : [], policy_allowed: true },
        });
      }

      return route.fulfill({ json: {} });
    });

    await page.goto("/code");
    await page.waitForLoadState("networkidle");

    // Configure Step-by-Step Plan task
    await page.getByPlaceholder(/Add rate limiting middleware/i).fill("Rate Limiter Middleware");
    await page
      .getByPlaceholder(/Describe what to build/i)
      .fill("Implement token bucket rate limiter and unit tests.");
    await page.getByPlaceholder("/Users/you/Projects/my-repo").fill("/Users/nagen/Projects/demo-repo");
    await page.getByRole("button", { name: /Step-by-Step Plan/i }).click();
    await page.getByRole("button", { name: /Launch Coding Task/i }).click();

    // Plan Approval Card
    await expect(page.getByText("Review & Approve Step-by-Step Plan")).toBeVisible();
    const firstStepTitle = page
      .locator("xpath=//label[normalize-space()='Step Title']/..//input")
      .first();
    await expect(firstStepTitle).toHaveValue("Create rate limiter middleware");

    // Edit step title + reassign subtask model
    await firstStepTitle.fill("Create token-bucket rate limiter");
    const modelSelects = page.locator(
      "xpath=//label[normalize-space()='Assigned Model']/..//select"
    );
    await modelSelects.first().selectOption("claude-sonnet-4");

    // Capture Light & Dark Plan Approval screenshots
    await setThemeMode(page, "light");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-plan-approval-light.png"),
      fullPage: true,
    });
    await setThemeMode(page, "dark");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-plan-approval-dark.png"),
      fullPage: true,
    });

    // Approve & Execute Plan -> Permission Gate -> Allow Once
    await page.getByRole("button", { name: /Approve & Execute Plan/i }).click();
    await expect(page.getByText("Run unit test suite in worktree", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Allow Once" }).click();

    // Unified Diff Viewer
    await expect(page.getByText("Changes & Diff Review")).toBeVisible();
    await expect(page.getByText("src/middleware/rateLimit.ts").first()).toBeVisible();
    await expect(page.getByText("+export function createRateLimiter(limit: number) {")).toBeVisible();

    // Capture Light & Dark Diff Viewer screenshots
    await setThemeMode(page, "light");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-diff-viewer-light.png"),
      fullPage: true,
    });
    await setThemeMode(page, "dark");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "code-diff-viewer-dark.png"),
      fullPage: true,
    });

    // Promote to Automation
    await page.getByRole("button", { name: /Promote to Automation/i }).click();
    await expect(page.getByRole("heading", { name: "Promote to Automation" })).toBeVisible();
    await page.getByRole("button", { name: /Create Automation/i }).click();
    await expect(page.getByText("Automation Created")).toBeVisible();
    await page.getByRole("button", { name: "Done" }).last().click();

    // Apply to Repo
    await page.getByRole("button", { name: /Apply to Repo/i }).click();
    await expect(page.getByRole("heading", { name: "Apply Changes to Repository" })).toBeVisible();
    await page.getByRole("button", { name: /Apply & Commit/i }).click();
    await expect(page.getByText("a1b2c3d4")).toBeVisible();

    // Verify /automations renders promoted code_task + diff_summary + Deferred (GPU Busy) + deep link
    await page.route("**/api/v1/automations**", async (route) => {
      const url = route.request().url();
      if (url.includes("/automations/runs")) {
        return route.fulfill({
          json: {
            runs: [
              {
                id: "run-promoted-1",
                automation_id: "auto-promoted-1",
                automation_name: "Rate Limiter Middleware",
                status: "awaiting_approval",
                trigger_source: "manual",
                dry_run: false,
                model_id: "qwen2.5-coder:32b",
                output_text: "Generated rate limiter diff.",
                citations: [],
                folder_changes: [],
                code_task_id: taskId,
                diff_summary: { file_count: 2, additions: 70, deletions: 0, has_changes: true },
                dlp_redactions: 0,
                dlp_categories: [],
                prompt_tokens: 100,
                completion_tokens: 200,
                duration_ms: 1500,
                started_at: "2026-12-27T03:00:00Z",
              },
              {
                id: "run-deferred-gpu",
                automation_id: "auto-promoted-1",
                automation_name: "Rate Limiter Middleware",
                status: "deferred",
                trigger_source: "cron",
                dry_run: false,
                model_id: "qwen2.5-coder:32b",
                output_text: "",
                error_message: "Deferred while interactive GPU inference is busy.",
                citations: [],
                folder_changes: [],
                code_task_id: null,
                diff_summary: null,
                dlp_redactions: 0,
                dlp_categories: [],
                prompt_tokens: 0,
                completion_tokens: 0,
                duration_ms: 5,
                started_at: "2026-12-27T02:50:00Z",
              },
            ],
          },
        });
      }
      if (url.includes("/automations/templates")) return route.fulfill({ json: { templates: [] } });
      if (url.includes("/automations/scheduler/status")) {
        return route.fulfill({ json: { running: true, active_jobs: 1 } });
      }
      if (url.includes("/automations/tray-preference")) {
        return route.fulfill({ json: { keep_running_in_tray: true } });
      }
      return route.fulfill({
        json: {
          automations: promotedAutomation ? [promotedAutomation] : [],
          pending_approvals: 1,
          policy_allowed: true,
        },
      });
    });

    await page.goto("/automations");
    await page.waitForLoadState("networkidle");
    await page.getByRole("tab", { name: /Run Inbox/i }).click();

    await expect(page.getByText("Deferred (GPU Busy)")).toBeVisible();
    await expect(page.getByText("2 files")).toBeVisible();
    await expect(page.getByText("+70")).toBeVisible();
    const deepLink = page.getByRole("link", { name: /Open in Coding Agent/i }).first();
    await expect(deepLink).toHaveAttribute("href", `/code?task=${taskId}`);

    await setThemeMode(page, "light");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "automations-code-task-run-light.png"),
      fullPage: true,
    });
    await setThemeMode(page, "dark");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "automations-code-task-run-dark.png"),
      fullPage: true,
    });

    await deepLink.click();
    await page.waitForURL(`**/code?task=${taskId}`);
    await expect(page.getByRole("heading", { name: "Rate Limiter Middleware" })).toBeVisible();
  });

  test("Settings -> Enterprise Policy Coding Agent Policy section rendering and toggle/roots editing", async ({
    page,
  }) => {
    ensureScreenshotDir();

    let currentPolicy = {
      catalog_url: null,
      catalog_exclusive: false,
      require_sha256: false,
      airplane_lock_enforced: false,
      allow_automations: true,
      allow_code_agent: true,
      code_agent_allow_shell: false,
      require_code_approval: true,
      code_agent_allowed_roots: ["/Users/nagen/Projects"],
      opencode_binary_path: "/Users/nagen/.vesper/bin/opencode",
      locked_fields: [],
      policy_source: "user_settings",
      policy_file: null,
    };

    await page.route("**/api/v1/enterprise/policy", async (route: Route) => {
      if (route.request().method() === "PUT") {
        const patch = route.request().postDataJSON();
        currentPolicy = { ...currentPolicy, ...patch };
        return route.fulfill({ json: currentPolicy });
      }
      return route.fulfill({ json: currentPolicy });
    });

    await page.goto("/settings?tab=security");
    await page.waitForLoadState("networkidle");

    const panel = page.getByTestId("enterprise-policy-panel");
    await expect(panel).toBeVisible();
    await expect(panel.getByRole("heading", { name: "Coding Agent Policy" })).toBeVisible();

    const shellSwitch = panel.getByRole("switch", { name: "Allow Shell Execution" });
    await expect(shellSwitch).toHaveAttribute("aria-checked", "false");
    await shellSwitch.click();
    await expect(shellSwitch).toHaveAttribute("aria-checked", "true");

    const rootsInput = panel.getByLabel("Allowed Workspace Roots");
    await rootsInput.fill("/Users/nagen/Projects\n/Users/nagen/Sandbox");

    const saveBtn = panel.getByRole("button", { name: "Save Policy Settings" });
    await expect(saveBtn).toBeEnabled();
    await saveBtn.click();
    await expect(panel.getByText("Enterprise policy settings saved.")).toBeVisible();

    // Scroll Coding Agent Policy into view and capture Light & Dark screenshots
    await panel.getByRole("heading", { name: "Coding Agent Policy" }).scrollIntoViewIfNeeded();
    await setThemeMode(page, "light");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "settings-coding-agent-policy-light.png"),
      fullPage: true,
    });
    await setThemeMode(page, "dark");
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "settings-coding-agent-policy-dark.png"),
      fullPage: true,
    });
  });

  test("Diff Viewer Discard Worktree flow transitions task to discarded", async ({
    page,
  }) => {
    const taskId = "task-discard-1";
    let status = "ready_to_apply";

    await page.route("**/api/v1/code/**", async (route: Route) => {
      const url = route.request().url();
      const method = route.request().method();
      if (url.includes("/runtime/status")) {
        return route.fulfill({
          json: {
            runtime_id: "opencode",
            display_name: "OpenCode Runtime",
            license: "MIT",
            installable: true,
            available: true,
            binary_path: "/usr/local/bin/opencode",
            tag: "v1.2.0",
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
      if (url.includes("/code/models")) return route.fulfill({ json: { models: MOCK_MODELS } });
      if (url.includes("/code/presets")) return route.fulfill({ json: { presets: MOCK_PRESETS } });
      if (url.includes(`/code/tasks/${taskId}/discard`) && method === "POST") {
        status = "discarded";
        return route.fulfill({
          json: {
            id: taskId,
            title: "Experimental Refactor",
            prompt: "Try refactor",
            workspace_root: "/Users/nagen/Projects/demo-repo",
            team: MOCK_PRESETS[0].team,
            orchestration_mode: "delegated",
            timeout_seconds: 300,
            status,
            worktree_path: null,
            subtasks: [],
            pending_permissions: [],
            permission_history: [],
            events: [],
            output_summary: "",
          },
        });
      }
      if (url.includes(`/code/tasks/${taskId}/diff`)) {
        return route.fulfill({
          json: {
            has_changes: true,
            files: [{ path: "src/temp.ts", status: "modified", additions: 3, deletions: 1 }],
            patch: "@@ -1 +1 @@\n-old\n+new",
          },
        });
      }
      const singleTaskPayload = {
        id: taskId,
        title: "Experimental Refactor",
        prompt: "Try refactor",
        workspace_root: "/Users/nagen/Projects/demo-repo",
        team: MOCK_PRESETS[0].team,
        orchestration_mode: "delegated",
        timeout_seconds: 300,
        status,
        worktree_path: "/Users/nagen/Projects/demo-repo/.worktrees/task-discard-1",
        subtasks: [],
        pending_permissions: [],
        permission_history: [],
        events: [],
        output_summary: "",
      };
      if (url.endsWith(`/code/tasks/${taskId}`) && method === "GET") {
        return route.fulfill({ json: singleTaskPayload });
      }
      if (url.includes("/code/tasks")) {
        return route.fulfill({
          json: {
            tasks: [singleTaskPayload],
            policy_allowed: true,
          },
        });
      }
      return route.fulfill({ json: {} });
    });

    await page.goto(`/code?task=${taskId}`);
    await page.waitForLoadState("networkidle");

    await expect(page.getByText("Changes & Diff Review")).toBeVisible();
    await page.getByRole("button", { name: /Discard Worktree/i }).click();
    await expect(page.getByRole("heading", { name: /Discard Worktree/i })).toBeVisible();
    await page.getByRole("button", { name: /Discard Worktree/i }).last().click();
    await expect(page.getByText("Discarded").first()).toBeVisible();
  });
});
