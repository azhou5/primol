#!/usr/bin/env python3
"""Join locally downloaded ReFRAME A00095/A00191 tables with the published split manifest."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey

HERE = Path(__file__).resolve().parent


def _inchikey_prefix(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    ik = MolToInchiKey(mol)
    return ik.split("-")[0] if ik else None


def _canon(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build local ReFRAME A00095 -> A00191 split CSV from reframedb.org exports.")
    ap.add_argument("--a00095", required=True, help="CSV with columns SMILES,Y (axenic broth screen A00095)")
    ap.add_argument("--a00191", required=True, help="CSV with columns SMILES,Y (intramacrophage screen A00191)")
    ap.add_argument(
        "--manifest",
        default=str(HERE / "reframe_egfr_cc30_split_manifest.csv"),
        help="Path to split manifest (inchikey_prefix, origin)",
    )
    ap.add_argument("--output", default=str(HERE / "reframe_a00095_to_a00191_egfr_cc30.csv"))
    args = ap.parse_args()

    df95 = pd.read_csv(args.a00095)[["SMILES", "Y"]].dropna().copy()
    df95["SMILES"] = df95["SMILES"].map(_canon)
    df95["inchikey_prefix"] = df95["SMILES"].map(_inchikey_prefix)
    df95 = df95.dropna(subset=["SMILES", "inchikey_prefix"]).groupby("inchikey_prefix", as_index=False).agg(
        SMILES=("SMILES", "first"), y_a00095=("Y", lambda s: int(s.astype(float).max() >= 0.5))
    )

    df191 = pd.read_csv(args.a00191)[["SMILES", "Y"]].dropna().copy()
    df191["SMILES"] = df191["SMILES"].map(_canon)
    df191["inchikey_prefix"] = df191["SMILES"].map(_inchikey_prefix)
    df191 = df191.dropna(subset=["inchikey_prefix"]).groupby("inchikey_prefix", as_index=False).agg(
        y_a00191=("Y", lambda s: int(s.astype(float).max() >= 0.5))
    )

    merged = df95.merge(df191, on="inchikey_prefix", how="inner")
    manifest = pd.read_csv(args.manifest)
    out = manifest.merge(merged, on="inchikey_prefix", how="inner")
    out["Y"] = out.apply(lambda r: int(r["y_a00191"]) if r["origin"] == "test" else int(r["y_a00095"]), axis=1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out[["SMILES", "Y", "origin"]].to_csv(out_path, index=False)
    print(f"Wrote {len(out)} / {len(manifest)} matched rows -> {out_path}")
    print(out.groupby("origin")["Y"].agg(["count", "sum", "mean"]))


if __name__ == "__main__":
    main()
