#!/usr/bin/env python3
"""Persist the Qwen4 custom-.strata Vision fixes in the Strata base image.

The patch is intentionally strict and idempotent: a new upstream source layout
fails the Docker build instead of silently producing an image without Vision.
"""
from pathlib import Path

ROOT = Path("/opt/strata/terminal")


def replace_once(relpath: str, old: str, new: str) -> None:
    path = ROOT / relpath
    if not path.is_file():
        raise SystemExit(f"[vision-patch] required source file is missing: {path}")

    source = path.read_text(encoding="utf-8")
    if new in source:
        print(f"[vision-patch] already applied: {relpath}")
        return

    count = source.count(old)
    if count != 1:
        raise SystemExit(
            f"[vision-patch] expected exactly one patch anchor in {relpath}, found {count}; "
            "upstream Strata source changed, refusing an unsafe build"
        )

    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    print(f"[vision-patch] patched: {relpath}")


# 1. Resolve the Qwen4 build from base_family/base_model when a custom
#    model label and custom .strata filename hide the actual build tier.
replace_once(
    "strata_control/qwen4_family.py",
    "    return None\n\n\ndef build_of_file(path)",
    "    family = str(cfg.get(\"base_family\") or \"\").lower()\n"
    "    base = str(cfg.get(\"base_model\") or \"\")\n"
    "    if family == FAMILY:\n"
    "        for build in BUILDS:\n"
    "            if base.casefold() == build.casefold():\n"
    "                return build\n"
    "    return None\n\n\ndef build_of_file(path)",
)

# 2. Make launch use the same complete config resolver, not only model_name
#    or a canonical .strata filename.
replace_once(
    "strata_cli/launch/runner.py",
    'q4_build = qwen4_family.build_of_model_name(cfg.get("model_name")) or qwen4_family.build_of_file(qwen4_family.model_arg(cfg.get("args")))',
    "q4_build = qwen4_family.build_of_config(cfg)",
)

# 3. Keep Vision enabled for custom Qwen4 builds in the serving layer and
#    resolve the build consistently in both engine-selection paths.
replace_once(
    "serve/qwen4_kind.py",
    'not qwen4_family.vision_ready(qwen4_family.build_of_model_name(cfg.get("model_name")), be)',
    "not qwen4_family.vision_ready(build, be)",
)
replace_once(
    "serve/qwen4_kind.py",
    'build = qwen4_family.build_of_model_name(cfg.get("model_name")) or qwen4_family.build_of_file(qwen4_family.model_arg(cfg.get("args")))',
    'build = qwen4_family.build_of_config(cfg)',
)
replace_once(
    "serve/qwen4_kind.py",
    'build = qwen4_family.build_of_model_name(cfg.get("model_name")) or qwen4_family.build_of_file(qwen4_family.model_arg(args)) or qwen4_family.DEFAULT_BUILD',
    'build = qwen4_family.build_of_config(cfg, args) or qwen4_family.DEFAULT_BUILD',
)

# 4. Report Vision support for the standalone Q4 Lite engine in /props and
#    /v1/models, just as the API does for the other in-process vision engines.
replace_once(
    "serve/server.py",
    'return bool((self.hy4 or self.inkling or getattr(self, "ling32", False)) and (getattr(self.engine, "info", None) or {}).get("images") == 1)',
    'return bool((self.hy4 or self.inkling or getattr(self, "ling32", False) or getattr(self, "q4s", False)) and (getattr(self.engine, "info", None) or {}).get("images") == 1)',
)

# Fail the image build on syntax errors in the patched modules.
import py_compile
for relpath in (
    "strata_control/qwen4_family.py",
    "strata_cli/launch/runner.py",
    "serve/qwen4_kind.py",
    "serve/server.py",
):
    py_compile.compile(str(ROOT / relpath), doraise=True)

print("[vision-patch] all Qwen4 Vision fixes are present and compile successfully")
