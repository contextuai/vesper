"""
Shared model family & official logo resolution for Vesper.

Provides:
- ``infer_model_family(text)`` covering 18+ open-weight model families
  (Qwen, Gemma/CodeGemma, Llama, DeepSeek, Mistral, Phi, SmolLM, NVIDIA,
  Cohere, Zhipu/GLM, Moonshot/Kimi, MiniMax, Yi, InternLM, StepFun, IBM
  Granite, OpenAI OSS, Claude).
- ``LOCAL_LOGO_PATHS``: offline-bundled ``/model-logos/<key>.svg`` assets
  under ``frontend/public/model-logos/``.
- ``EXTERNAL_LOGO_URLS``: CDN SVG URLs used in the static GitHub Pages
  ``models.json`` manifest and ``index.html``.
- ``resolve_local_logo_url(model)``: upgrades stale generic icons (e.g.
  Alibaba Cloud, Google Gemini, or fallback HuggingFace icons) to the
  model's bundled official SVG while preserving custom HF creator avatars.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

_FAMILY_KEYWORDS = (
    ("qwen", ("qwen", "qwq")),
    ("gemma", ("gemma", "codegemma")),
    ("llama", ("llama", "codellama")),
    ("deepseek", ("deepseek",)),
    ("mistral", ("mistral", "mixtral", "devstral", "ministral", "codestral")),
    ("phi", ("phi-", "phi2", "phi3", "phi4")),
    ("smollm", ("smollm", "smolvlm")),
    ("nvidia", ("nvidia", "nemotron")),
    ("cohere", ("cohere", "command-r", "aya-")),
    ("zhipu", ("glm", "zhipu", "chatglm")),
    ("moonshot", ("kimi", "moonshot")),
    ("minimax", ("minimax",)),
    ("yi", ("/yi-", "yi-1.5", "yi-coder")),
    ("internlm", ("internlm", "internvl")),
    ("stepfun", ("stepfun", "step-")),
    ("ibm", ("granite", "ibm-")),
    ("openai", ("gpt-oss", "openai")),
    ("claude", ("claude",)),
)

_CANONICAL_LOGO_KEY = {
    "qwen": "qwen",
    "gemma": "gemma",
    "codegemma": "gemma",
    "llama": "llama",
    "deepseek": "deepseek",
    "mistral": "mistral",
    "phi": "phi",
    "smollm": "smollm",
    "nvidia": "nvidia",
    "cohere": "cohere",
    "zhipu": "zhipu",
    "moonshot": "moonshot",
    "minimax": "minimax",
    "yi": "yi",
    "internlm": "internlm",
    "stepfun": "stepfun",
    "ibm": "ibm",
    "openai": "openai",
    "claude": "claude",
}

LOCAL_LOGO_PATHS: Dict[str, str] = {
    key: f"/model-logos/{key}.svg" for key in set(_CANONICAL_LOGO_KEY.values())
}

_LOBE_ICON_SLUGS: Dict[str, str] = {
    "qwen": "qwen-color.svg",
    "gemma": "gemma-color.svg",
    "llama": "meta-color.svg",
    "deepseek": "deepseek-color.svg",
    "mistral": "mistral-color.svg",
    "phi": "microsoft-color.svg",
    "smollm": "huggingface-color.svg",
    "nvidia": "nvidia-color.svg",
    "cohere": "cohere-color.svg",
    "zhipu": "zhipu-color.svg",
    "moonshot": "moonshot.svg",
    "minimax": "minimax-color.svg",
    "yi": "yi-color.svg",
    "internlm": "internlm-color.svg",
    "stepfun": "stepfun-color.svg",
    "ibm": "ibm.svg",
    "openai": "openai.svg",
    "claude": "claude-color.svg",
}

EXTERNAL_LOGO_URLS: Dict[str, str] = {
    fam: f"https://unpkg.com/@lobehub/icons-static-svg@latest/icons/{slug}"
    for fam, slug in _LOBE_ICON_SLUGS.items()
}

_STALE_PLACEHOLDER_PREFIXES = (
    "https://cdn.simpleicons.org/alibabacloud",
    "https://cdn.simpleicons.org/googlegemini",
    "https://cdn.simpleicons.org/huggingface",
    "https://cdn.simpleicons.org/meta",
    "https://cdn.simpleicons.org/deepseek",
    "https://cdn.simpleicons.org/mistralai",
    "https://cdn.simpleicons.org/microsoft",
)


def infer_model_family(text: str) -> str:
    """Infer canonical model family key from repo_id, name, or id."""
    low = (text or "").lower()
    for fam, needles in _FAMILY_KEYWORDS:
        if any(n in low for n in needles):
            return fam
    return "custom"


def get_external_logo_url(family: str) -> str:
    """Return official CDN SVG URL for a model family (GitHub Pages manifest)."""
    key = _CANONICAL_LOGO_KEY.get((family or "").lower(), "smollm")
    return EXTERNAL_LOGO_URLS.get(key, EXTERNAL_LOGO_URLS["smollm"])


def is_stale_placeholder_logo(url: Optional[str]) -> bool:
    if not url or not isinstance(url, str):
        return True
    low = url.strip().lower()
    return any(low.startswith(pref) for pref in _STALE_PLACEHOLDER_PREFIXES)


def resolve_local_logo_url(model: Dict[str, Any]) -> Optional[str]:
    """Return the best offline-safe logo URL for Vesper UI.

    Always prefers bundled ``/model-logos/<family>.svg`` for recognized families
    (including upgrading stale ``alibabacloud`` / ``googlegemini`` simpleicons URLs).
    For unknown/custom families, preserves custom creator avatars (such as
    auto-discovered HuggingFace org avatars) when not a stale placeholder.
    """
    raw_fam = str(model.get("family") or "").strip().lower()
    key = _CANONICAL_LOGO_KEY.get(raw_fam)
    if not key:
        inferred = infer_model_family(
            " ".join(
                str(model.get(k) or "")
                for k in ("id", "name", "hf_repo")
            )
        )
        key = _CANONICAL_LOGO_KEY.get(inferred)

    if key and key in LOCAL_LOGO_PATHS:
        return LOCAL_LOGO_PATHS[key]

    existing = model.get("logo_url")
    if isinstance(existing, str) and existing.strip() and not is_stale_placeholder_logo(existing):
        return existing.strip()

    return None
