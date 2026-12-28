"""
Shared model family & official logo resolution for Vesper.

Provides:
- ``infer_model_family(text)`` covering 29+ open-weight model families
  (Qwen, Gemma/CodeGemma, Llama/meta-models, DeepSeek, Mistral, Phi, SmolLM,
  NVIDIA, Cohere, Zhipu/GLM, Moonshot/Kimi, Baidu/ERNIE, Stability AI,
  RecursiveSI/recursive learning, Sakana AI, MiniMax, Yi/01.AI, InternLM,
  StepFun, IBM Granite, Liquid AI, AI2/OLMo, Nous Research, TII/Falcon,
  LG EXAONE, Arcee AI, Upstage/Solar, OpenAI OSS, Claude).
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
    ("recursive", ("recursivesi", "flint-", "_flint", "/flint", "recursive-coder", "-rlm-")),
    ("sakana", ("sakanaai", "tinyswallow")),
    ("deepseek", ("deepseek",)),
    ("nous", ("nousresearch", "hermes-", "nous-hermes")),
    ("nvidia", ("nvidia", "nemotron")),
    ("minimax", ("minimax",)),
    ("baidu", ("ernie", "paddlepaddle", "paddleocr", "baidu")),
    ("stability", ("stablelm", "stable-code", "stabilityai")),
    ("moonshot", ("kimi", "moonshot")),
    ("zhipu", ("glm", "zhipu", "chatglm", "zai-org/", "thudm")),
    ("cohere", ("cohere", "command-r", "aya-", "tiny-aya")),
    ("mistral", ("mistral", "mixtral", "devstral", "ministral", "codestral", "pixtral")),
    ("phi", ("phi-", "phi2", "phi3", "phi4", "bitnet")),
    ("smollm", ("smollm", "smolvlm", "huggingfacetb/")),
    ("yi", ("/yi-", "yi-1.5", "yi-coder", "01-ai/")),
    ("internlm", ("internlm", "internvl", "intern-s1")),
    ("stepfun", ("stepfun", "step-", "step3")),
    ("ibm", ("granite", "ibm-")),
    ("liquid", ("liquidai", "lfm2", "lfm3", "/lfm-")),
    ("allenai", ("allenai", "olmo", "olmoe", "tulu-")),
    ("tii", ("tiiuae", "falcon3", "falcon-", "/falcon")),
    ("lgai", ("exaone", "lgai-")),
    ("arcee", ("arcee", "supernova-medius", "trinity-mini", "virtuoso-")),
    ("upstage", ("upstage", "solar-")),
    ("openai", ("gpt-oss", "openai")),
    ("claude", ("claude",)),
    ("qwen", ("qwen", "qwq")),
    ("gemma", ("gemma", "codegemma")),
    ("llama", ("llama", "codellama", "meta-models/", "muse-glimmer")),
)

_CANONICAL_LOGO_KEY = {
    "qwen": "qwen",
    "qwen3": "qwen",
    "qwen3.5": "qwen",
    "gemma": "gemma",
    "gemma4": "gemma",
    "codegemma": "gemma",
    "llama": "llama",
    "meta-models": "llama",
    "deepseek": "deepseek",
    "mistral": "mistral",
    "phi": "phi",
    "smollm": "smollm",
    "nvidia": "nvidia",
    "cohere": "cohere",
    "zhipu": "zhipu",
    "moonshot": "moonshot",
    "baidu": "baidu",
    "stability": "stability",
    "recursive": "recursive",
    "sakana": "sakana",
    "minimax": "minimax",
    "yi": "yi",
    "internlm": "internlm",
    "stepfun": "stepfun",
    "ibm": "ibm",
    "liquid": "liquid",
    "allenai": "allenai",
    "nous": "nous",
    "tii": "tii",
    "lgai": "lgai",
    "arcee": "arcee",
    "upstage": "upstage",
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
    "baidu": "baidu-color.svg",
    "stability": "stability-color.svg",
    "sakana": "sakana.svg",
    "minimax": "minimax-color.svg",
    "yi": "yi-color.svg",
    "internlm": "internlm-color.svg",
    "stepfun": "stepfun-color.svg",
    "ibm": "ibm.svg",
    "liquid": "liquid.svg",
    "nous": "nousresearch.svg",
    "tii": "tii.svg",
    "lgai": "lg-color.svg",
    "arcee": "arcee-color.svg",
    "upstage": "upstage-color.svg",
    "openai": "openai.svg",
    "claude": "claude-color.svg",
}

EXTERNAL_LOGO_URLS: Dict[str, str] = {
    fam: f"https://unpkg.com/@lobehub/icons-static-svg@latest/icons/{slug}"
    for fam, slug in _LOBE_ICON_SLUGS.items()
}
EXTERNAL_LOGO_URLS["allenai"] = (
    "https://cdn-avatars.huggingface.co/v1/production/uploads/652db071b62cf1f8463221e2/CxxwFiaomTa1MCX_B7-pT.png"
)
EXTERNAL_LOGO_URLS["recursive"] = (
    "https://cdn-avatars.huggingface.co/v1/production/uploads/6a7166893cf1b834b1a7dfff/B8aWcllku8aYdub8_vi2A.png"
)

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
