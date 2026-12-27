import { useState, useEffect } from "react";
import { BrowserRouter, Routes, Route, Navigate, useNavigate } from "react-router-dom";
import { DesktopAuthProvider } from "@/lib/desktop-auth";
import { ThemeProvider } from "@/components/providers/theme-provider";
import { AiModeProvider } from "@/contexts/ai-mode-context";
import { BackendStatusProvider } from "@/contexts/backend-status-context";
import { DesktopLayout } from "@/components/navigation/desktop-layout";
import { WindowTitle } from "@/components/shell/window-title";
import ChatPage from "@/routes/chat";
import PersonasPage from "@/routes/personas";
import AnalyticsPage from "@/routes/analytics";
import ModelsPage from "@/routes/models";
import LocalServerPage from "@/routes/local-server";
import SettingsPage from "@/routes/settings";
import KnowledgePage from "@/routes/knowledge";
import MemoryPage from "@/routes/memory";
import AutomationsPage from "@/routes/automations";
import CodePage from "@/routes/code";
import WizardPage from "@/routes/wizard";
import { UpdateNotifier } from "@/components/update-notifier";

function isWizardComplete(): boolean {
  try {
    const data = localStorage.getItem("contextuai-solo-wizard");
    if (!data) return false;
    return JSON.parse(data).completed === true;
  } catch {
    return false;
  }
}

function RequireWizard({ children }: { children: React.ReactNode }) {
  if (!isWizardComplete()) {
    return <Navigate to="/wizard" replace />;
  }
  return <>{children}</>;
}

const isTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

/** Updates the HTML splash screen status text. */
function updateSplash(text: string) {
  const el = document.getElementById("splash-status");
  if (el) el.textContent = text;
}

/** Hides the HTML splash screen. */
function hideSplash() {
  const el = document.getElementById("splash");
  if (el) el.style.display = "none";
}

/** Waits for the backend sidecar to be healthy before rendering children. */
function SidecarGate({ children }: { children: React.ReactNode }) {
  const [ready, setReady] = useState(!isTauri); // dev mode: no gate

  useEffect(() => {
    if (!isTauri) { hideSplash(); return; }

    let cancelled = false;
    const check = async () => {
      const url = "http://127.0.0.1:18741/health";

      for (let attempt = 0; attempt < 60; attempt++) {
        if (cancelled) return;
        try {
          const resp = await fetch(url);
          if (resp.ok) {
            hideSplash();
            setReady(true);
            return;
          }
        } catch {
          // sidecar not up yet
        }
        updateSplash(
          attempt < 5
            ? "Starting backend..."
            : `Starting backend... (${attempt}s)`
        );
        await new Promise((r) => setTimeout(r, 1000));
      }
      updateSplash("Backend failed to start. Please restart the app.");
    };

    check();
    return () => { cancelled = true; };
  }, []);

  if (ready) return <>{children}</>;
  return null; // splash screen in index.html is visible
}

function TrayNavigateListener() {
  const navigate = useNavigate();

  useEffect(() => {
    if (!isTauri) return;
    let unlisten: (() => void) | undefined;
    import("@tauri-apps/api/event")
      .then(({ listen }) =>
        listen<string>("vesper:navigate", (event) => {
          if (typeof event.payload === "string" && event.payload.startsWith("/")) {
            navigate(event.payload);
          }
        })
      )
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {});
    return () => {
      if (unlisten) unlisten();
    };
  }, [navigate]);

  return null;
}

export default function App() {
  return (
    <SidecarGate>
      <UpdateNotifier />
      <DesktopAuthProvider>
        <ThemeProvider>
          <AiModeProvider>
          <BackendStatusProvider>
          <BrowserRouter>
            <WindowTitle />
            <TrayNavigateListener />
            <Routes>
              <Route path="/wizard" element={<WizardPage />} />
              <Route element={<RequireWizard><DesktopLayout /></RequireWizard>}>
                <Route path="/" element={<ChatPage />} />
                <Route path="/automations" element={<AutomationsPage />} />
                <Route path="/code" element={<CodePage />} />
                <Route path="/models" element={<ModelsPage />} />
                <Route path="/server" element={<LocalServerPage />} />
                <Route path="/personas" element={<PersonasPage />} />
                <Route path="/knowledge" element={<KnowledgePage />} />
                <Route path="/memory" element={<MemoryPage />} />
                <Route path="/analytics" element={<AnalyticsPage />} />
                <Route path="/settings" element={<SettingsPage />} />
              </Route>
            </Routes>
          </BrowserRouter>
          </BackendStatusProvider>
          </AiModeProvider>
        </ThemeProvider>
      </DesktopAuthProvider>
    </SidecarGate>
  );
}
