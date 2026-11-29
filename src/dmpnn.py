from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdchem

ATOM_TYPES = ["C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "B", "Si", "Se", "*"]
HYB_TYPES = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
    rdchem.HybridizationType.SP3D,
    rdchem.HybridizationType.SP3D2,
    rdchem.HybridizationType.UNSPECIFIED,
]
BOND_TYPES = [
    rdchem.BondType.SINGLE,
    rdchem.BondType.DOUBLE,
    rdchem.BondType.TRIPLE,
    rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    rdchem.BondStereo.STEREONONE,
    rdchem.BondStereo.STEREOZ,
    rdchem.BondStereo.STEREOE,
    rdchem.BondStereo.STEREOCIS,
    rdchem.BondStereo.STEREOTRANS,
    rdchem.BondStereo.STEREOANY,
]


def _onek(x, allowed):
    if x not in allowed:
        x = allowed[-1]
    v = [0] * len(allowed)
    v[allowed.index(x)] = 1
    return v


def atom_feats(a: rdchem.Atom):
    return (
        _onek(a.GetSymbol(), ATOM_TYPES)
        + _onek(min(a.GetDegree(), 5), [0, 1, 2, 3, 4, 5])
        + _onek(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
        + _onek(min(a.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])
        + _onek(a.GetHybridization(), HYB_TYPES)
        + [int(a.GetIsAromatic())]
        + [int(a.IsInRing())]
        + [a.GetMass() * 0.01]
    )


def bond_feats(b: rdchem.Bond):
    return (
        _onek(b.GetBondType(), BOND_TYPES)
        + [int(b.GetIsConjugated()), int(b.IsInRing())]
        + _onek(b.GetStereo(), BOND_STEREO)
    )


ATOM_FDIM = len(atom_feats(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_FDIM = len(bond_feats(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smi: str) -> dict | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    n = mol.GetNumAtoms()
    if n == 0:
        return None
    atom_x = np.array([atom_feats(a) for a in mol.GetAtoms()], dtype=np.float32)

    edge_src, edge_dst, bond_x = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_feats(b)
        for s, d in ((i, j), (j, i)):
            edge_src.append(s)
            edge_dst.append(d)
            bond_x.append(bf)

    if len(bond_x) == 0:
        bond_x_arr = np.zeros((0, BOND_FDIM), dtype=np.float32)
        edge_idx = np.zeros((2, 0), dtype=np.int64)
        msg_idx = np.zeros((2, 0), dtype=np.int64)
    else:
        bond_x_arr = np.array(bond_x, dtype=np.float32)
        edge_idx = np.array([edge_src, edge_dst], dtype=np.int64)
        msg_src, msg_dst = [], []
        for cur in range(len(edge_src)):
            a, b_ = edge_src[cur], edge_dst[cur]
            for prev in range(len(edge_src)):
                k, a2 = edge_src[prev], edge_dst[prev]
                if a2 == a and k != b_:
                    msg_src.append(prev)
                    msg_dst.append(cur)
        msg_idx = (
            np.array([msg_src, msg_dst], dtype=np.int64)
            if msg_src
            else np.zeros((2, 0), dtype=np.int64)
        )

    return {
        "atom_x": atom_x,
        "bond_x": bond_x_arr,
        "edge_idx": edge_idx,
        "msg_idx": msg_idx,
        "n_atoms": n,
        "n_bonds": len(bond_x),
    }


def collate_graphs(graphs: list[dict]) -> dict:
    atom_x_all, bond_x_all, edge_idx_all, msg_idx_all = [], [], [], []
    atom_batch, bond_batch = [], []
    n_atom_off, n_bond_off = 0, 0
    for i, g in enumerate(graphs):
        atom_x_all.append(torch.from_numpy(g["atom_x"]))
        bond_x_all.append(torch.from_numpy(g["bond_x"]))
        e = torch.from_numpy(g["edge_idx"]).long().clone()
        e += n_atom_off
        edge_idx_all.append(e)
        m = torch.from_numpy(g["msg_idx"]).long().clone()
        m += n_bond_off
        msg_idx_all.append(m)
        atom_batch.append(torch.full((g["n_atoms"],), i, dtype=torch.long))
        bond_batch.append(torch.full((g["n_bonds"],), i, dtype=torch.long))
        n_atom_off += g["n_atoms"]
        n_bond_off += g["n_bonds"]

    return {
        "atom_x": torch.cat(atom_x_all, 0).float(),
        "bond_x": (
            torch.cat(bond_x_all, 0).float()
            if bond_x_all
            else torch.zeros((0, BOND_FDIM))
        ),
        "edge_idx": (
            torch.cat(edge_idx_all, 1)
            if edge_idx_all
            else torch.zeros((2, 0), dtype=torch.long)
        ),
        "msg_idx": (
            torch.cat(msg_idx_all, 1)
            if msg_idx_all
            else torch.zeros((2, 0), dtype=torch.long)
        ),
        "atom_batch": torch.cat(atom_batch),
        "bond_batch": (
            torch.cat(bond_batch)
            if bond_batch
            else torch.zeros((0,), dtype=torch.long)
        ),
        "n_graphs": len(graphs),
    }


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros((dim_size, src.shape[-1]), device=src.device, dtype=src.dtype)
    out.scatter_add_(0, index.unsqueeze(-1).expand_as(src), src)
    return out


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    s = _scatter_sum(src, index, dim_size)
    cnt = torch.zeros((dim_size,), device=src.device, dtype=src.dtype)
    cnt.scatter_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    return s / cnt.clamp(min=1).unsqueeze(-1)


class DMPNN(nn.Module):
    def __init__(
        self,
        atom_fdim: int = ATOM_FDIM,
        bond_fdim: int = BOND_FDIM,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.depth = depth
        self.W_in = nn.Linear(atom_fdim + bond_fdim, hidden, bias=False)
        self.W_msg = nn.Linear(hidden, hidden, bias=False)
        self.W_atom = nn.Linear(atom_fdim + hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, batch):
        ax = batch["atom_x"]
        bx = batch["bond_x"]
        edge_idx = batch["edge_idx"]
        msg_idx = batch["msg_idx"]
        atom_batch = batch["atom_batch"]

        src = edge_idx[0]
        h0 = self.act(self.W_in(torch.cat([ax[src], bx], dim=-1)))
        h = h0
        for _ in range(self.depth):
            agg = _scatter_sum(h[msg_idx[0]], msg_idx[1], dim_size=h.shape[0])
            h = self.act(h0 + self.W_msg(agg))
            h = self.dropout(h)

        dst = edge_idx[1]
        atom_msg = _scatter_sum(h, dst, dim_size=ax.shape[0])
        atom_h = self.act(self.W_atom(torch.cat([ax, atom_msg], dim=-1)))
        atom_h = self.dropout(atom_h)
        graph_h = _scatter_mean(atom_h, atom_batch, dim_size=batch["n_graphs"])
        return atom_h, graph_h


class LincsImputer(nn.Module):
    def __init__(
        self,
        n_desc: int = 55,
        n_lincs: int = 1632,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dmpnn = DMPNN(hidden=hidden, depth=depth, dropout=dropout)
        self.desc = nn.Sequential(
            nn.Linear(n_desc, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 2),
            nn.Linear(128, 64),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + 64, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_lincs),
        )

    def forward(self, batch):
        _, graph_h = self.dmpnn(batch)
        desc_h = self.desc(batch["desc"])
        return self.head(torch.cat([graph_h, desc_h], -1))
