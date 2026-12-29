# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""Mechanical verification suite for MD-Diffusion-Suite."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch

from comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from core.flagship import (
    clarity_guide,
    confluence_blend_candidates,
    ht_scheduler_sigmas,
    noise_decay_sigmas,
    spectral_guardrail_post_step,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_FILENAMES = (
    "md_quantum_physics",
    "md_quantum_v2",
    "md_captain_quantum",
    "md_master_guider",
    "md_nag",
    "md_standing_wave",
    "md_pingpong_v2_internal",
    "md_pingpong_internal",
    "md_omni_core",
    "biosphere",
    "md_wavelet_",
    "md_decomposer_",
)

FORBIDDEN_CONTENT_RX = re.compile(
    r"INTERNAL\s*/\s*CONFIDENTIAL|NOT FOR PUBLIC DISTRIBUTION|Biosphere|"
    r"Standing Wave|Captain Quantum|[CcDdEe]:\\|HELD_FOR_ALEX|"
    r"md_quantum|md_omni_core|md_wavelet|md_master_guider|md_standing_wave",
    re.IGNORECASE,
)


def _all_lua_files() -> list[Path]:
    return sorted((REPO_ROOT / "hotstep").rglob("*.lua"))


def _all_doc_files() -> list[Path]:
    return sorted(p for p in (REPO_ROOT / "docs").rglob("*") if p.is_file())


def test_zero_forbidden_files_and_ip_leaks() -> None:
    lua_files = _all_lua_files()
    doc_files = _all_doc_files()
    assert len(lua_files) == 65, f"Expected 65 clean deduplicated Lua files, got {len(lua_files)}"

    for path in lua_files + doc_files:
        bn = path.name.lower()
        for bad in FORBIDDEN_FILENAMES:
            assert bad not in bn, f"Forbidden filename detected: {path}"
        text = path.read_text(encoding="utf-8", errors="replace")
        match = FORBIDDEN_CONTENT_RX.search(text)
        assert match is None, f"IP/path leak in {path.relative_to(REPO_ROOT)}: {match.group(0)!r}"


def test_lua_files_structure_and_headers() -> None:
    lua_files = _all_lua_files()
    assert len(lua_files) == 65
    for path in lua_files:
        text = path.read_text(encoding="utf-8")
        assert len(text.strip()) > 50, f"Lua file unexpectedly tiny: {path}"
        assert text.lstrip().startswith("--"), f"Lua file missing comment header: {path}"
        parent = path.parent.name
        if parent == "guiders":
            assert re.search(r"\bguidance\s*=", text), f"Missing guidance table in {path.name}"
        elif parent == "schedulers":
            assert re.search(r"\bscheduler\s*=", text), f"Missing scheduler table in {path.name}"
        elif parent == "solvers" and path.name != "md_audio_tiled_core.lua":
            assert re.search(r"\b(solver|postprocess)\s*=", text), f"Missing solver/postprocess table in {path.name}"


def test_animated_svg_and_readme_spec() -> None:
    svg_path = REPO_ROOT / "assets" / "md_diffusion_suite_header_animated.svg"
    assert svg_path.exists(), "Animated SVG header missing"
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "\u2014" not in svg_text, "Em dash found in animated SVG"
    assert "<script" not in svg_text.lower(), "JavaScript is forbidden in GitHub README SVG"
    assert 'viewBox="0 0 690 350"' in svg_text
    assert "<animate" in svg_text and "<animateMotion" in svg_text
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists(), "README.md missing"
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "\u2014" not in readme_text, "Em dash found in README.md"
    assert "assets/md_diffusion_suite_header_animated.svg" in readme_text
    for lua_path in _all_lua_files():
        assert lua_path.name in readme_text, f"{lua_path.name} missing from README.md catalog"


def _find_cpp_compiler() -> tuple[str, list[str]] | None:
    for name in ("g++", "clang++"):
        exe = shutil.which(name)
        if exe:
            return exe, ["-std=c++20", "-fsyntax-only"]
    llvm_clang = Path(r"C:\Program Files\LLVM\bin\clang++.exe")
    if llvm_clang.exists():
        return str(llvm_clang), ["-std=c++20", "-fsyntax-only"]
    return None


def test_cpp20_headers_present_and_compile() -> None:
    expected = [
        "md_clarity.hpp",
        "md_ht_scheduler.hpp",
        "md_noise_decay.hpp",
        "md_spectral_guardrail.hpp",
        "md_confluence.hpp",
    ]
    for name in expected:
        hp = REPO_ROOT / "core" / name
        assert hp.exists(), f"Missing C++20 header: {hp}"
        txt = hp.read_text(encoding="utf-8")
        assert "#pragma once" in txt
        assert "SPDX-License-Identifier: GPL-3.0-or-later" in txt

    compiler = _find_cpp_compiler()
    if compiler is None:
        pytest.skip("No C++20 compiler (g++/clang++) found in PATH")

    exe, flags = compiler
    smoke_cpp = "\n".join(
        [f'#include "{name}"' for name in expected]
        + [
            "int main() {",
            "  auto s1 = md::ht_scheduler::generate_sigmas(16);",
            "  auto s2 = md::noise_decay::generate_sigmas(16);",
            "  return (s1.size() == 16 && s2.size() == 16) ? 0 : 1;",
            "}",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "smoke.cpp"
        src.write_text(smoke_cpp, encoding="utf-8")
        cmd = [exe, *flags, f"-I{REPO_ROOT / 'core'}", str(src)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"C++20 compile failed:\n{res.stderr}"


def test_comfyui_nodes_and_forward_passes() -> None:
    expected_keys = {
        "MDClarityGuider",
        "MDHTScheduler",
        "MDNoiseDecayScheduler",
        "MDSpectralGuardrail",
        "MDConfluenceBlend",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected_keys
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected_keys

    torch.manual_seed(42)
    cond = {"samples": torch.randn(1, 8, 32)}
    uncond = {"samples": torch.randn(1, 8, 32)}

    # 1. MD Clarity V1
    clarity_node = NODE_CLASS_MAPPINGS["MDClarityGuider"]()
    (guided,) = clarity_node.apply(cond, uncond, guidance_scale=3.0, strength=0.15)
    assert guided["samples"].shape == cond["samples"].shape
    assert torch.isfinite(guided["samples"]).all()

    # 2. MD HT Scheduler v5.1
    ht_node = NODE_CLASS_MAPPINGS["MDHTScheduler"]()
    (sigmas_ht,) = ht_node.get_sigmas(steps=24, auto_shift_ref=30)
    assert sigmas_ht.shape == (24,)
    assert float(sigmas_ht[0]) == pytest.approx(1.0, abs=1e-5)
    assert torch.isfinite(sigmas_ht).all()

    # 3. MD Noise Decay V2 (all 6 algorithms)
    nd_node = NODE_CLASS_MAPPINGS["MDNoiseDecayScheduler"]()
    for algo in ("polynomial", "sigmoidal", "piecewise", "fourier", "exponential", "gaussian"):
        (sigmas_nd,) = nd_node.get_sigmas(steps=20, algorithm=algo, smooth_window=3)
        assert sigmas_nd.shape == (20,)
        assert float(sigmas_nd[0]) == pytest.approx(1.0, abs=1e-5)
        assert torch.isfinite(sigmas_nd).all()

    # 4. MD Spectral Guardrail (Layer 1 + Layer 2)
    sg_node = NODE_CLASS_MAPPINGS["MDSpectralGuardrail"]()
    guarded, scale = sg_node.guard(
        cond,
        prev_latent=uncond,
        ref_hf_energy=1.5,
        layer1_enabled=True,
        layer2_enabled=True,
    )
    assert guarded["samples"].shape == cond["samples"].shape
    assert 0.0 < scale <= 1.0
    assert torch.isfinite(guarded["samples"]).all()

    # 5. MD Confluence V5b (all 3 disagreement modes)
    cf_node = NODE_CLASS_MAPPINGS["MDConfluenceBlend"]()
    for mode in ("adaptive", "damp", "amplify"):
        blended, eff_mix = cf_node.blend(cond, uncond, sigma=0.45, inertia_mag=0.4, disagreement_mode=mode)
        assert blended["samples"].shape == cond["samples"].shape
        assert 0.0 <= eff_mix <= 1.0
        assert torch.isfinite(blended["samples"]).all()
