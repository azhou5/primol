from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .fragmentation import canonical_smiles, fragment_molecule

ENDPOINT_PRESETS: Dict[str, Dict[str, str]] = {
    "ames": {
        "task": (
            "Ames bacterial reverse mutation mutagenicity "
            "(small molecule that induces genetic mutations in the in vitro Ames mutagenicity assay)"
        ),
        "dataset": "Ames mutagenicity benchmark (binary classification of mutagenic vs. non-mutagenic compounds)",
    },
    "bbb": {
        "task": (
            "Blood-brain barrier penetration "
            "(small molecule capable of crossing the mammalian blood-brain barrier into the central nervous system)"
        ),
        "dataset": "Blood-brain barrier penetration benchmark (binary classification of BBB-permeable vs. non-permeable compounds)",
    },
    "hia": {
        "task": (
            "High human intestinal absorption "
            "(small molecule achieving high oral absorption across the human gastrointestinal tract)"
        ),
        "dataset": "Human intestinal absorption benchmark (binary classification of high vs. low oral intestinal absorption compounds)",
    },
    "pampa": {
        "task": "High passive membrane permeability in the parallel artificial membrane permeability assay (PAMPA)",
        "dataset": "Parallel artificial membrane permeability assay (PAMPA) benchmark (binary classification of high vs. low passive membrane permeability compounds)",
    },
    "cyp2d6": {
        "task": (
            "Human cytochrome P450 2D6 (CYP2D6) metabolic substrate "
            "(small molecule selectively recognized and oxidized by the human CYP2D6 enzyme)"
        ),
        "dataset": "Human cytochrome P450 2D6 (CYP2D6) substrate selectivity benchmark (binary classification of CYP2D6 substrates vs. non-substrates)",
    },
    "cyp2c9": {
        "task": (
            "Human cytochrome P450 2C9 (CYP2C9) metabolic substrate "
            "(small molecule selectively recognized and oxidized by the human CYP2C9 enzyme)"
        ),
        "dataset": "Human cytochrome P450 2C9 (CYP2C9) substrate selectivity benchmark (binary classification of CYP2C9 substrates vs. non-substrates)",
    },
    "egfr_a431": {
        "task": (
            "In vitro dual human EGFR tyrosine kinase inhibition (biochemical IC50/Ki <= 200 nM) "
            "and intact human A-431 epidermoid carcinoma cell antiproliferation (cellular IC50/GI50 <= 500 nM), "
            "in a biochemical-to-cellular oncology transfer from cell-free kinase screening "
            "(requiring both potent EGFR kinase binding and passive mammalian plasma membrane permeability "
            "to achieve sub-micromolar intracellular efficacy against millimolar cytosolic ATP)"
        ),
        "dataset": (
            "In vitro biochemical-to-cellular oncology transfer from cell-free purified human EGFR tyrosine kinase "
            "inhibition assays (IC50/Ki <= 200 nM) to intact EGFR-overexpressing human A-431 epidermoid carcinoma "
            "cell antiproliferation assays (IC50/GI50 <= 500 nM)"
        ),
    },
    "reframe_macrophage": {
        "task": (
            "In vitro efficacy against intracellular Mycobacterium tuberculosis (H37Rv) inside cultured "
            "RAW 264.7 murine macrophages without host macrophage cytotoxicity, in a cross-assay transfer from "
            "extracellular broth screening (requiring both antitubercular activity and favorable macrophage "
            "membrane permeation, intracellular/phagosomal accumulation, low non-specific serum binding in "
            "2.5% FBS, and low host cytotoxicity)"
        ),
        "dataset": (
            "Cross-assay transfer from cell-free axenic M. tuberculosis broth screening (7H9) to an in vitro "
            "72-hour cell-based high-content microscopy screen at 10 uM (RPMI-1640, 2.5% FBS) measuring "
            "intracellular M. tuberculosis H37Rv growth inhibition and RAW 264.7 macrophage survival"
        ),
    },
}


def build_directional_prompt(
    parent_smiles: str,
    candidates: List[str],
    task_description: str,
    dataset_description: str = "",
    parent_description: str = "",
) -> Tuple[str, str]:
    """Label-blind causality prompt used in PRIMOL-LLM (never passes ground-truth Y)."""
    system_prompt = (
        "You are an expert medicinal chemist. You are given a parent molecule, its description, "
        "a specific property task, and a list of substructure candidate SMILES. Your task is to "
        "determine whether each candidate substructure favors or disfavors the target property.\n"
        'Return ONLY a JSON object with a single key "causalities" and a list of integer values '
        "aligned to the candidate order:\n"
        "1 if the substructure is favorable for the target property (supports efficacy or "
        "favorable physicochemical/permeation/safety properties)\n"
        "-1 if the substructure is unfavorable for the target property (lacks relevant activity, "
        "or introduces permeability, retention, serum-binding, cytotoxicity, or physicochemical liabilities)\n"
        "0 if it is genuinely unclear or neutral."
    )
    user_prompt = (
        f"Molecule SMILES: {parent_smiles}\n"
        f"Molecule Description: {parent_description or 'N/A'}\n"
        f"Task: {task_description or 'N/A'}\n"
        f"Dataset: {dataset_description or 'N/A'}\n"
        f"Candidate Substructure SMILES List: {json.dumps(candidates)}\n\n"
        "Return one label per candidate, in the same order as the list.\n"
        'Output strictly JSON: {"causalities": [<int>, <int>, ...]}'
    )
    return system_prompt, user_prompt


def parse_causalities(text: str, n_expected: int) -> Optional[List[int]]:
    match = re.search(r"\{[^{}]*\"causalities\"[^{}]*\}", text, flags=re.S)
    blob = match.group(0) if match else text
    try:
        data = json.loads(blob)
    except Exception:
        return None
    vals = data.get("causalities") if isinstance(data, dict) else None
    if not isinstance(vals, list) or len(vals) != n_expected:
        return None
    out = []
    for v in vals:
        if v not in (-1, 0, 1):
            return None
        out.append(int(v))
    return out


def _call_claude_cli(
    system_prompt: str,
    user_prompt: str,
    model: str = "claude-opus-5-5",
    effort: str = "low",
    timeout: int = 120,
) -> str:
    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("`claude` CLI not found on PATH; use --provider openai_compat or install Claude Code.")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    cmd = [
        claude_bin,
        "-p",
        "--model",
        model,
        "--effort",
        effort,
        "--tools",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--system-prompt",
        system_prompt,
        user_prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"claude CLI exited {res.returncode}: {res.stderr.strip()[:300]}")
    return res.stdout


def _call_openai_compat(
    system_prompt: str,
    user_prompt: str,
    model: str,
    base_url: str,
    api_key_env: str = "OPENAI_API_KEY",
    timeout: int = 120,
) -> str:
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable {api_key_env} is not set.")
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def aggregate_passes(
    calls_jsonl: Path,
    train_df: pd.DataFrame,
    frags_by_smiles: Dict[str, List[str]],
    required_passes: int = 3,
    directional_flip: bool = True,
) -> Tuple[Dict[str, Dict[str, List]], Dict[str, Dict[str, List]], Dict[str, Any]]:
    """Aggregate K self-consistency passes into all_entered and paired pools.

    For directional_flip=True, raw favorable/unfavorable judgments `s` are
    inverted to `-s` on inactive anchors (Y=0).
    """
    by_smi: Dict[str, Dict[int, List[int]]] = {}
    if calls_jsonl.is_file():
        with open(calls_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("ok") and isinstance(rec.get("causalities"), list):
                    by_smi.setdefault(str(rec["smiles"]), {})[int(rec["pass_idx"])] = rec["causalities"]

    all_entered: Dict[str, Dict[str, List]] = {}
    paired: Dict[str, Dict[str, List]] = {}
    n_unanimous = 0
    n_total_frags = 0

    for _, row in train_df.iterrows():
        smi = str(row["SMILES"]).strip()
        y = int(round(float(row["Y"])))
        cands = frags_by_smiles.get(smi) or frags_by_smiles.get(canonical_smiles(smi) or "")
        if not cands or len(cands) < 2:
            continue
        passes = by_smi.get(smi) or by_smi.get(canonical_smiles(smi) or "") or {}
        if not all(p in passes and len(passes[p]) == len(cands) for p in range(1, required_passes + 1)):
            continue

        consensus = []
        for idx in range(len(cands)):
            votes = [passes[p][idx] for p in range(1, required_passes + 1)]
            n_total_frags += 1
            if all(v == 1 for v in votes):
                raw = 1
                n_unanimous += 1
            elif all(v == -1 for v in votes):
                raw = -1
                n_unanimous += 1
            else:
                raw = 0
            label = (-raw) if (directional_flip and y == 0) else raw
            consensus.append(label)

        entry = {"Rationales": list(cands), "plausibility": consensus}
        all_entered[smi] = entry
        if 1 in consensus and -1 in consensus:
            paired[smi] = entry

    stats = {
        "n_entered": len(all_entered),
        "n_paired": len(paired),
        "pair_coverage_pct": round(100.0 * len(paired) / max(1, len(all_entered)), 2),
        "unanimous_nonzero_pct": round(100.0 * n_unanimous / max(1, n_total_frags), 2),
    }
    return all_entered, paired, stats


def build_offline_cache(
    data_csv: Path,
    out_dir: Path,
    run_name: str,
    task_description: str,
    dataset_description: str = "",
    provider: str = "claude_cli",
    model: str = "claude-opus-5-5",
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
    passes: int = 3,
    workers: int = 4,
    max_frags: int = 10,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_csv)
    train_df = df[df["origin"] == "train"].drop_duplicates(subset=["SMILES"]).reset_index(drop=True)

    frags_path = out_dir / f"{run_name}_fragments.json"
    if frags_path.is_file():
        frags_by_smi = json.loads(frags_path.read_text(encoding="utf-8"))
    else:
        frags_by_smi = {}
        for smi in train_df["SMILES"].astype(str).str.strip():
            cands = fragment_molecule(smi, max_frags=max_frags)
            if len(cands) >= 2:
                frags_by_smi[smi] = cands
        frags_path.write_text(json.dumps(frags_by_smi, indent=2), encoding="utf-8")

    calls_jsonl = out_dir / f"{run_name}_calls.jsonl"
    done_keys = set()
    if calls_jsonl.is_file():
        with open(calls_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("ok"):
                        done_keys.add((str(rec["smiles"]), int(rec["pass_idx"])))

    jobs = [
        (smi, frags_by_smi[smi], p)
        for smi in frags_by_smi
        for p in range(1, passes + 1)
        if (smi, p) not in done_keys
    ]

    def _run_one(item: Tuple[str, List[str], int]) -> Dict[str, Any]:
        smi, cands, p_idx = item
        sys_p, usr_p = build_directional_prompt(smi, cands, task_description, dataset_description)
        try:
            if provider == "claude_cli":
                raw = _call_claude_cli(sys_p, usr_p, model=model)
            else:
                raw = _call_openai_compat(sys_p, usr_p, model=model, base_url=base_url, api_key_env=api_key_env)
            parsed = parse_causalities(raw, len(cands))
            return {
                "smiles": smi,
                "pass_idx": p_idx,
                "directional_flip": True,
                "n_candidates": len(cands),
                "ok": parsed is not None,
                "causalities": parsed,
            }
        except Exception as exc:
            return {"smiles": smi, "pass_idx": p_idx, "directional_flip": True, "ok": False, "error": str(exc)}

    if jobs:
        with open(calls_jsonl, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for rec in (f.result() for f in as_completed(ex.submit(_run_one, j) for j in jobs)):
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()

    all_entered, paired, stats = aggregate_passes(
        calls_jsonl, train_df, frags_by_smi, required_passes=passes, directional_flip=True
    )
    (out_dir / f"{run_name}_all_entered.json").write_text(json.dumps(all_entered, indent=2), encoding="utf-8")
    (out_dir / f"{run_name}_paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (out_dir / f"{run_name}_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
