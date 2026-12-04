export interface ParsedHuggingFaceInput {
  repo: string;
  filename?: string;
  subdirHint?: string;
}

const HF_HOST_PREFIX_RE =
  /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//i;

function safeDecode(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

export function isHuggingFaceUrl(raw: string): boolean {
  return HF_HOST_PREFIX_RE.test((raw ?? "").trim());
}

/**
 * Normalize a pasted HuggingFace URL or shorthand string into `owner/repo`,
 * plus optional `.gguf` file path (from `/blob/...` or `/resolve/...` URLs)
 * or subdirectory hint (from `/tree/...` URLs).
 */
export function parseHuggingFaceInput(raw: string): ParsedHuggingFaceInput {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) {
    return { repo: "" };
  }

  const withoutQueryOrHash = trimmed.split("?")[0].split("#")[0].trim();
  const withoutHost = withoutQueryOrHash
    .replace(HF_HOST_PREFIX_RE, "")
    .replace(/^models\/+/i, "")
    .replace(/^\/+|\/+$/g, "");

  const parts = withoutHost.split("/").filter(Boolean);
  if (parts.length < 2) {
    return { repo: withoutHost || trimmed };
  }

  const repo = `${parts[0]}/${parts[1]}`;
  const rest = parts.slice(2);

  if (rest.length >= 3 && (rest[0] === "blob" || rest[0] === "resolve")) {
    const filePath = safeDecode(rest.slice(2).join("/"));
    if (filePath.toLowerCase().endsWith(".gguf")) {
      return { repo, filename: filePath };
    }
    return { repo };
  }

  if (rest.length >= 2 && rest[0] === "tree") {
    const subdirHint = safeDecode(rest.slice(2).join("/")).replace(/^\/+|\/+$/g, "");
    return subdirHint ? { repo, subdirHint } : { repo };
  }

  if (rest.length >= 1) {
    const joined = safeDecode(rest.join("/"));
    if (joined.toLowerCase().endsWith(".gguf")) {
      return { repo, filename: joined };
    }
  }

  return { repo };
}
