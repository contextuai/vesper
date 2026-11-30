import { Outlet } from "react-router-dom";
import DesktopSidebar from "./desktop-sidebar";

export function DesktopLayout() {
  return (
    <div className="h-screen flex flex-col overflow-hidden bg-neutral-50 dark:bg-neutral-950">
      <div className="flex flex-1 min-h-0">
        <div className="relative h-full">
          <DesktopSidebar />
        </div>

        <main className="flex-1 overflow-y-auto transition-all duration-300 app-ambient">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
