import { useEffect } from "react";

/**
 * Effect-only component that keeps `document.title` set to Vesper.
 */
export function WindowTitle() {
  useEffect(() => {
    document.title = "Vesper";
  }, []);

  return null;
}

export default WindowTitle;
