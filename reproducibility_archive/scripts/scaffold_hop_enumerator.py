#!/usr/bin/env python3
"""Scaffold-hop enumeration helpers (bioisosteric core edits)."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True)


def _safe_products(mol, rxn) -> set[str]:
    if mol is None:
        return set()
    out: set[str] = set()
    try:
        products = rxn.RunReactants((mol,))
    except Exception:
        return out
    for prod_tuple in products:
        for prod in prod_tuple:
            try:
                Chem.SanitizeMol(prod)
                out.add(Chem.MolToSmiles(prod, canonical=True, isomericSmiles=True))
            except Exception:
                continue
    return out


# Single aza-nitrogen scan on aromatic six-rings (one C -> N per product).
_AZA_RXN = AllChem.ReactionFromSmarts(
    "[cH:1]1[c:2][c:3][c:4][c:5][c:6]1>>[n:1]1[c:2][c:3][c:4][c:5][c:6]1"
)

# Phenyl -> pyridine at ring connection (when entire ring is phenyl-like).
_PYRIDINE_RXN = AllChem.ReactionFromSmarts(
    "c1ccccc1>>c1ccncc1"
)

# Thiophene / furan isosteres on isolated phenyl (conservative single-template).
_THIOPHENE_RXN = AllChem.ReactionFromSmarts(
    "c1ccccc1>>c1ccsc1"
)


def enumerate_scaffold_hops(smiles: str) -> set[str]:
    """Return analogues intended to change Murcko scaffold via small core bioisosteres."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()

    analogues: set[str] = set()
    for rxn in (_AZA_RXN, _PYRIDINE_RXN, _THIOPHENE_RXN):
        analogues.update(_safe_products(mol, rxn))

    # Also try aza scan on each ring separately via substructure replacement.
    for atom in mol.GetAtoms():
        if atom.GetIsAromatic() and atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0:
            rw = Chem.RWMol(mol)
            idx = atom.GetIdx()
            rw.GetAtomWithIdx(idx).SetAtomicNum(7)
            rw.GetAtomWithIdx(idx).SetFormalCharge(0)
            try:
                Chem.SanitizeMol(rw)
                analogues.add(Chem.MolToSmiles(rw, canonical=True, isomericSmiles=True))
            except Exception:
                pass

    analogues.discard(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return analogues


if __name__ == "__main__":
    test = "N#CC[C@H]1[C@@H](O)CC(=O)N1c1cc(Cl)c(C#N)cc1F"
    hops = enumerate_scaffold_hops(test)
    print(f"Seed: {test}")
    print(f"Original scaffold: {murcko_scaffold_smiles(test)}")
    for s in sorted(hops)[:10]:
        print(f"  hop: {s}  scaffold: {murcko_scaffold_smiles(s)}")
