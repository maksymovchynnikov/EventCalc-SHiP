"""BEBC chamber-volume acceptance and explicit two-track selections.

Defaults implement the E>1 GeV per-lepton phenomenological recast, not the
complete historical HNL analysis. See bebc_cuts.md for sources and omissions.
"""

from dataclasses import dataclass
import numpy as np
from eventcalc.sensitivity import PreparedAcceptance, Selection
from eventcalc.experiments.pair import PairCuts, transverse_mass as transverse_mass
from eventcalc.transport import ray_box_intervals


@dataclass(frozen=True)
class Box:
    lower: tuple = (-1.785, -1.26, 404.0)
    upper: tuple = (1.785, 1.26, 405.85)

    def __post_init__(self):
        a, b = np.asarray(self.lower), np.asarray(self.upper)
        if a.shape != (3,) or b.shape != (3,) or not np.all(np.isfinite([a, b])) or np.any(b <= a):
            raise ValueError("Box bounds must be finite ordered three-vectors")

    def intervals(self, origins, momenta):
        """Forward ray distances [entry, exit]; zero interval for a miss/rest state."""
        return ray_box_intervals(origins, momenta, self.lower, self.upper)


@dataclass(frozen=True)
class BEBCConfig:
    lower: tuple = (-1.785, -1.26, 404.0)
    upper: tuple = (1.785, 1.26, 405.85)
    daughter_energy_min_GeV: float = 1.0
    track_p_min_GeV: float = 0.0
    pair_energy_min_GeV: float = 0.0
    opposite_charge: bool = True
    transverse_mass_max_GeV: float | None = None
    transverse_axis: tuple | None = None
    efficiency: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "lower", tuple(self.lower))
        object.__setattr__(self, "upper", tuple(self.upper))
        Box(self.lower, self.upper)
        PairCuts(
            self.track_p_min_GeV,
            self.pair_energy_min_GeV,
            self.opposite_charge,
            self.transverse_mass_max_GeV,
        )
        if not np.isfinite(self.daughter_energy_min_GeV) or self.daughter_energy_min_GeV < 0:
            raise ValueError("Daughter energy threshold must be finite and nonnegative")
        if not np.isfinite(self.efficiency) or not 0 <= self.efficiency <= 1:
            raise ValueError("Efficiency must lie in [0,1]")
        if not isinstance(self.opposite_charge, bool):
            raise ValueError("opposite_charge must be boolean")
        if self.transverse_axis is not None:
            axis = np.asarray(self.transverse_axis, float)
            if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
                raise ValueError("transverse_axis must be an explicit nonzero finite vector")
            object.__setattr__(self, "transverse_axis", tuple(axis))
        if self.transverse_mass_max_GeV is not None and self.transverse_axis is None:
            raise ValueError("A transverse-mass cut requires an explicit transverse_axis")


class BEBCResponse:
    def __init__(self, config=None):
        self.config = config or BEBCConfig()
        self.geometry = self.config
        self.selections = tuple(
            Selection(n, min_particles=0, energy_min=0.0)
            for n in ("decay_in_volume", "selected_pair", "ee", "mumu", "emu", "selected_leptons")
        )

    def prepare(self, batch):
        (p, d, v, w, o), mass = batch.arrays()
        ids = np.asarray(batch.pdg_ids)
        q = np.asarray(batch.charges, float)
        if (
            ids.shape != v.shape
            or not np.issubdtype(ids.dtype, np.integer)
            or q.shape != v.shape
            or np.any(~np.isfinite(q))
        ):
            raise ValueError(
                "BEBC requires integer daughter pdg_ids and finite charges matching visibility"
            )
        if np.any((v | (d[..., 3] > 0)) & (ids == 0)):
            raise ValueError("Nonpadding daughters require PDG IDs")
        momentum = np.linalg.norm(p[:, :3], axis=1)
        if np.any((momentum == 0) & (w != 0)):
            raise ValueError("Stationary parents are unsupported")
        c = self.config
        lo, hi = Box(c.lower, c.upper).intervals(o, p[:, :3])
        boost = np.divide(mass, momentum, out=np.zeros_like(momentum), where=momentum > 0)
        selected = PairCuts(
            c.track_p_min_GeV, c.pair_energy_min_GeV, c.opposite_charge, c.transverse_mass_max_GeV
        ).select(d, q, v, transverse_axis=c.transverse_axis)
        selected &= np.all(~v | (d[..., 3] > c.daughter_energy_min_GeV), axis=1)
        tracks = v & (q != 0)
        electrons = np.sum(tracks & (np.abs(ids) == 11), axis=1)
        muons = np.sum(tracks & (np.abs(ids) == 13), axis=1)
        masks = (
            np.ones(len(p), bool),
            selected,
            selected & (electrons == 2),
            selected & (muons == 2),
            selected & (electrons == 1) & (muons == 1),
            selected & ((electrons + muons) == 2),
        )
        lower = []
        upper = []
        weights = []
        labels = []
        indices = []
        for i, mask in enumerate(masks):
            take = np.flatnonzero(mask & (hi > lo))
            lower.append(lo[take] * boost[take])
            upper.append(hi[take] * boost[take])
            weights.append(w[take] * (1.0 if i == 0 else c.efficiency))
            labels.append(np.full(len(take), i, np.int64))
            indices.append(take)
        return PreparedAcceptance(
            np.concatenate(lower),
            np.concatenate(upper),
            np.concatenate(weights),
            np.concatenate(labels),
            self.selections,
            self.geometry,
            event_index=np.concatenate(indices),
        )
