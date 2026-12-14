from typing import Union, Optional, Callable, Dict
import math
import warnings
import numpy as np
import torch

import ase.data
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from nequip.data import AtomicData, AtomicDataDict
from nequip.data.transforms import TypeMapper
import nequip.scripts.deploy


def nequip_calculator(model, **kwargs):
    """Build ASE Calculator directly from deployed model."""
    return NequIPCalculator.from_deployed_model(model, **kwargs)


class NequIPCalculator(Calculator):
    """NequIP ASE Calculator.

    Unit factors convert model quantities to ASE units. ``r_max`` is in model
    length units; input geometry is converted from Angstrom before prediction.
    AtomicData represents magnetic moments as unit directions and separate
    magnitudes. Only the magnitudes carry magnetic-moment units.

    .. warning::

        If you are running MD with custom species, please make sure to set the correct masses for ASE.

    """

    implemented_properties = [
        "energy",
        "energies",
        "forces",
        "stress",
        "free_energy",
        "spin_forces",
        "spin_forces_vert",
        "born_effective_charges",
        "piezoelectric",
        "atomic_dipole",
        "dipole",
    ]

    def __init__(
        self,
        model: torch.jit.ScriptModule,
        r_max: float,
        device: Union[str, torch.device],
        energy_units_to_eV: float = 1.0,
        length_units_to_A: float = 1.0,
        spin_units_to_ub: float = 1.0,
        transform: Callable = lambda x: x,
        charge_units_to_e: float = 1.0,
        spin_length_as_node: bool = False,
        **kwargs,
    ):
        Calculator.__init__(self, **kwargs)
        self.results = {}
        self.model = model
        assert isinstance(
            model, torch.nn.Module
        ), "To build a NequIPCalculator from a deployed model, use NequIPCalculator.from_deployed_model"
        self.r_max = r_max
        self.device = device
        for name, value in (
            ("energy_units_to_eV", energy_units_to_eV),
            ("length_units_to_A", length_units_to_A),
            ("spin_units_to_ub", spin_units_to_ub),
            ("charge_units_to_e", charge_units_to_e),
        ):
            try:
                factor = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a positive finite number") from exc
            if isinstance(value, bool) or not math.isfinite(factor) or factor <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            setattr(self, name, factor)
        self.transform = transform
        self.spin_length_as_node = spin_length_as_node
        self._last_spin_length = None

    @classmethod
    def from_deployed_model(
        cls,
        model_path,
        device: Union[str, torch.device] = "cpu",
        species_to_type_name: Optional[Dict[str, str]] = None,
        set_global_options: Union[str, bool] = "warn",
        **kwargs,
    ):
        # load model
        model, metadata = nequip.scripts.deploy.load_deployed_model(
            model_path=model_path,
            device=device,
            set_global_options=set_global_options,
        )
        r_max = float(metadata[nequip.scripts.deploy.R_MAX_KEY])

        # build typemapper
        type_names = metadata[nequip.scripts.deploy.TYPE_NAMES_KEY].split(" ")
        if species_to_type_name is None:
            # Default to species names
            warnings.warn(
                "Trying to use chemical symbols as NequIP type names; this may not be correct for your model! To avoid this warning, please provide `species_to_type_name` explicitly."
            )
            species_to_type_name = {s: s for s in ase.data.chemical_symbols}
        type_name_to_index = {n: i for i, n in enumerate(type_names)}
        chemical_symbol_to_type = {
            sym: type_name_to_index[species_to_type_name[sym]]
            for sym in ase.data.chemical_symbols
            if sym in species_to_type_name
            and species_to_type_name[sym] in type_name_to_index
        }
        if len(chemical_symbol_to_type) != len(type_names):
            raise ValueError(
                "The default mapping of chemical symbols as type names didn't make sense; please provide an explicit mapping in `species_to_type_name`"
            )
        transform = TypeMapper(chemical_symbol_to_type=chemical_symbol_to_type)

        # build nequip calculator
        if "transform" in kwargs:
            raise TypeError("`transform` not allowed here")
        length_key = AtomicDataDict.SPIN_LENGTH_KEY
        required_inputs = metadata[nequip.scripts.deploy.REQUIRED_INPUTS_KEY].split()
        if "spin_length_as_node" in kwargs:
            raise TypeError("spin_length_as_node is determined by the deployed model")
        return cls(
            model=model, r_max=r_max, device=device, transform=transform,
            spin_length_as_node=length_key in required_inputs, **kwargs,
        )

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if self.spin_length_as_node and not np.array_equal(
            atoms.arrays.get(AtomicDataDict.SPIN_LENGTH_KEY), self._last_spin_length
        ):
            changes.append(AtomicDataDict.SPIN_LENGTH_KEY)
        return changes

    def _prepare_model_data(self, atoms):
        """Convert ASE inputs without changing the caller's NumPy buffers.

        Neighbor selection uses ASE coordinates and an Angstrom cutoff; model
        geometry and the cell are then rescaled together, leaving image shifts
        dimensionless. AtomicData already separated spin direction and length:
        rescaling the direction would violate its unit-vector contract.
        """
        if self.spin_length_as_node:
            if not atoms.has("initial_magmoms"):
                raise ValueError("spin_length node model requires initial_magmoms for directions")
            if not atoms.has(AtomicDataDict.SPIN_LENGTH_KEY):
                raise ValueError("spin_length node model requires explicit per-atom spin_length in muB")
        data = AtomicData.from_ase(
            atoms=atoms, r_max=self.r_max * self.length_units_to_A
        )
        data[AtomicDataDict.POSITIONS_KEY] = (
            data[AtomicDataDict.POSITIONS_KEY] / self.length_units_to_A
        )
        if AtomicDataDict.CELL_KEY in data:
            data[AtomicDataDict.CELL_KEY] = (
                data[AtomicDataDict.CELL_KEY] / self.length_units_to_A
            )
        if AtomicDataDict.SPIN_LENGTH_KEY in data:
            data[AtomicDataDict.SPIN_LENGTH_KEY] = (
                data[AtomicDataDict.SPIN_LENGTH_KEY] / self.spin_units_to_ub
            )
        for k in AtomicDataDict.ALL_ENERGY_KEYS:
            if k in data:
                del data[k]
        data = self.transform(data)
        data = data.to(self.device)
        return AtomicData.to_AtomicDataDict(data)

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        """Calculate ASE properties from a graph expressed in model units."""
        Calculator.calculate(self, atoms)
        data = self._prepare_model_data(atoms)

        # predict + extract data
        out = self.model(data)
        if self.spin_length_as_node:
            self._last_spin_length = atoms.arrays[AtomicDataDict.SPIN_LENGTH_KEY].copy()
        self.results = {}
        # only store results the model actually computed to avoid KeyErrors
        if AtomicDataDict.TOTAL_ENERGY_KEY in out:
            self.results["energy"] = self.energy_units_to_eV * (
                out[AtomicDataDict.TOTAL_ENERGY_KEY]
                .detach()
                .cpu()
                .numpy()
                .reshape(tuple())
            )
            # "force consistant" energy
            self.results["free_energy"] = self.results["energy"]
        if AtomicDataDict.PER_ATOM_ENERGY_KEY in out:
            self.results["energies"] = self.energy_units_to_eV * (
                out[AtomicDataDict.PER_ATOM_ENERGY_KEY]
                .detach()
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        if AtomicDataDict.FORCE_KEY in out:
            # force has units eng / len:
            self.results["forces"] = (
                self.energy_units_to_eV / self.length_units_to_A
            ) * out[AtomicDataDict.FORCE_KEY].detach().cpu().numpy()
        if AtomicDataDict.SPIN_FORCE_KEY in out:
            # force has units eng / len:
            self.results["spin_forces"] = (
                self.energy_units_to_eV / self.spin_units_to_ub
            ) * out[AtomicDataDict.SPIN_FORCE_KEY].detach().cpu().numpy()
        if AtomicDataDict.SPIN_FORCE_VERT_KEY in out:
            # force has units eng / len:
            self.results["spin_forces_vert"] = (
                self.energy_units_to_eV / self.spin_units_to_ub
            ) * out[AtomicDataDict.SPIN_FORCE_VERT_KEY].detach().cpu().numpy()
        if AtomicDataDict.STRESS_KEY in out:
            stress = out[AtomicDataDict.STRESS_KEY].detach().cpu().numpy()
            stress = stress.reshape(3, 3) * (
                self.energy_units_to_eV / self.length_units_to_A**3
            )
            # ase wants voigt format
            stress_voigt = full_3x3_to_voigt_6_stress(stress)
            self.results["stress"] = stress_voigt
        if AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY in out:
            bec = out[AtomicDataDict.BORN_EFFECTIVE_CHARGE_KEY].detach().cpu().numpy()
            bec = bec.reshape(-1, 3, 3) * self.charge_units_to_e
            self.results["born_effective_charges"] = bec
        if AtomicDataDict.PIEZOELECTRIC_KEY in out:
            piezo = out[AtomicDataDict.PIEZOELECTRIC_KEY].detach().cpu().numpy()
            piezo = piezo.reshape(-1, 3, 3, 3) * (
                self.charge_units_to_e * self.length_units_to_A
            )
            self.results["piezoelectric"] = piezo
        if AtomicDataDict.ATOMIC_DIPOLE_KEY in out:
            atomic_dipole = out[AtomicDataDict.ATOMIC_DIPOLE_KEY].detach().cpu().numpy()
            atomic_dipole = atomic_dipole.reshape(-1, 3) * (
                self.charge_units_to_e * self.length_units_to_A
            )
            self.results["atomic_dipole"] = atomic_dipole
        if AtomicDataDict.TOTAL_DIPOLE_KEY in out:
            dipole = out[AtomicDataDict.TOTAL_DIPOLE_KEY].detach().cpu().numpy()
            dipole = dipole.reshape(-1, 3) * (
                self.charge_units_to_e * self.length_units_to_A
            )
            self.results["dipole"] = dipole
