import { createContext, useContext, useState, useEffect, useCallback, ReactNode } from "react";

export type Theme = "light" | "dark" | "system";

export type ColorThemeId =
  | "monochrome-ink"
  | "solo-terracotta"
  | "vesper-indigo"
  | "sovereign-emerald"
  | "cobalt-sapphire"
  | "amethyst-quartz"
  | "cyber-lagoon";

export interface ColorThemeOption {
  id: ColorThemeId;
  name: string;
  subtitle: string;
  primaryHex: string;
  surfaceDarkHex: string;
  surfaceLightHex: string;
  badge?: string;
}

export const M3_COLOR_THEMES: ColorThemeOption[] = [
  {
    id: "monochrome-ink",
    name: "Vesper Monochrome",
    subtitle: "Crisp black & white — paper light and obsidian dark",
    primaryHex: "#18181B",
    surfaceDarkHex: "#09090B",
    surfaceLightHex: "#FAFAFA",
    badge: "Default",
  },
  {
    id: "sovereign-emerald",
    name: "Vesper Emerald",
    subtitle: "Signature Vesper green — jade on deep forest obsidian",
    primaryHex: "#10B981",
    surfaceDarkHex: "#051510",
    surfaceLightHex: "#F0FAF5",
    badge: "Classic",
  },
  {
    id: "solo-terracotta",
    name: "Warm Ember (Terracotta)",
    subtitle: "Refined terracotta copper on warm espresso stone",
    primaryHex: "#E05A2B",
    surfaceDarkHex: "#12100E",
    surfaceLightHex: "#FAF7F2",
  },
  {
    id: "vesper-indigo",
    name: "Nocturne (Indigo)",
    subtitle: "Iris indigo on deep starlight slate",
    primaryHex: "#6366F1",
    surfaceDarkHex: "#0B0D14",
    surfaceLightHex: "#F8FAFC",
  },
  {
    id: "cobalt-sapphire",
    name: "Cobalt Sapphire (Ocean)",
    subtitle: "Royal cobalt on titanium navy",
    primaryHex: "#3B82F6",
    surfaceDarkHex: "#090E17",
    surfaceLightHex: "#F6F9FE",
  },
  {
    id: "amethyst-quartz",
    name: "Amethyst Quartz (Violet)",
    subtitle: "Electric violet on deep amethyst",
    primaryHex: "#8B5CF6",
    surfaceDarkHex: "#0E0B16",
    surfaceLightHex: "#FAF8FF",
  },
  {
    id: "cyber-lagoon",
    name: "Cyber Lagoon (Cyan)",
    subtitle: "Luminous cyan on abyssal teal-slate",
    primaryHex: "#06B6D4",
    surfaceDarkHex: "#071014",
    surfaceLightHex: "#F4FBFE",
  },
];

const COLOR_THEME_KEY = "contextuai-color-theme";
/** Set only when the user explicitly picks a theme; otherwise the default Vesper theme is used. */
const COLOR_THEME_EXPLICIT_KEY = "contextuai-color-theme-explicit";

const VALID_IDS = new Set<ColorThemeId>(M3_COLOR_THEMES.map((t) => t.id));

/** Brand default for Vesper: Black & White Monochrome. */
export const DEFAULT_COLOR_THEME: ColorThemeId = "monochrome-ink";

function readInitialColorTheme(): ColorThemeId {
  if (typeof window === "undefined") return DEFAULT_COLOR_THEME;
  try {
    const explicit = localStorage.getItem(COLOR_THEME_EXPLICIT_KEY) === "1";
    const stored = localStorage.getItem(COLOR_THEME_KEY) as ColorThemeId | null;
    if (explicit && stored && VALID_IDS.has(stored)) return stored;
  } catch {
    // ignore storage errors
  }
  return DEFAULT_COLOR_THEME;
}

interface ThemeContextType {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  resolvedTheme: "light" | "dark";
  colorTheme: ColorThemeId;
  setColorTheme: (colorTheme: ColorThemeId) => void;
  /** Clear the explicit choice and follow the default Vesper brand theme again. */
  resetColorThemeToBrand: () => void;
}

const ThemeContext = createContext<ThemeContextType>({
  theme: "system",
  setTheme: () => {},
  resolvedTheme: "dark",
  colorTheme: "monochrome-ink",
  setColorTheme: () => {},
  resetColorThemeToBrand: () => {},
});

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(() => {
    if (typeof window !== "undefined") {
      return (localStorage.getItem("theme") as Theme) || "system";
    }
    return "system";
  });

  const [colorTheme, setColorThemeState] = useState<ColorThemeId>(readInitialColorTheme);

  const getResolvedTheme = (t: Theme): "light" | "dark" => {
    if (t === "system") {
      return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    return t;
  };

  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() => getResolvedTheme(theme));

  const setColorTheme = useCallback((next: ColorThemeId) => {
    try {
      localStorage.setItem(COLOR_THEME_EXPLICIT_KEY, "1");
    } catch {
      // ignore
    }
    setColorThemeState(next);
  }, []);

  const resetColorThemeToBrand = useCallback(() => {
    try {
      localStorage.removeItem(COLOR_THEME_EXPLICIT_KEY);
    } catch {
      // ignore
    }
    setColorThemeState(DEFAULT_COLOR_THEME);
  }, []);

  useEffect(() => {
    const resolved = getResolvedTheme(theme);
    setResolvedTheme(resolved);
    const root = document.documentElement;
    root.classList.remove("light", "dark");
    root.classList.add(resolved);
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    const root = document.documentElement;
    root.dataset.colorTheme = colorTheme;
    localStorage.setItem(COLOR_THEME_KEY, colorTheme);
  }, [colorTheme]);

  useEffect(() => {
    if (theme !== "system") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const handler = () => {
      const resolved = getResolvedTheme("system");
      setResolvedTheme(resolved);
      document.documentElement.classList.remove("light", "dark");
      document.documentElement.classList.add(resolved);
    };
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, [theme]);

  return (
    <ThemeContext.Provider
      value={{ theme, setTheme, resolvedTheme, colorTheme, setColorTheme, resetColorThemeToBrand }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export const useTheme = () => useContext(ThemeContext);
