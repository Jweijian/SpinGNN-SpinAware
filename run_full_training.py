"""Train and evaluate Fe8892 with spin_length as an energy-model node input."""
from itertools import zip_longest
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from ase.io import iread

import allegro
import nequip
from nequip.data import AtomicData, AtomicDataDict, Collater, dataset_from_config
from nequip.scripts.train import main as train
from nequip.train import Trainer
from nequip.utils import Config
from nequip.utils._global_options import _set_global_options


ROOT = Path(__file__).resolve().parent
LOSSES = {'stress': 1.0, 'forces': 1.0, 'total_energy': [10.0, 'PerAtomMSELoss']}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_data(config):
    input_data = json.loads((ROOT / 'audit/preparation.json').read_text())
    smoke = json.loads((ROOT / 'audit/direct_spin_length_node_check.json').read_text())
    assert smoke['passed'] and smoke['present_in_node_attrs_and_node_features']
    assert smoke['FCC_energy_changes_when_only_spin_length_changes']
    assert input_data.get('dataset_splits', input_data.get('splits')) == [7114, 889, 889]
    for filename, expected in input_data['data_sha256'].items():
        assert sha(ROOT / 'data' / filename) == expected, filename

    manifest = json.loads((ROOT / 'data/frame_manifest.json').read_text())
    assert len(manifest) == 8892
    assert [row['split'] for row in manifest] == ['train'] * 7114 + ['val'] * 889 + ['test'] * 889
    assert [sum(bool(row['is_supplement']) for row in part) for part in
            (manifest[:7114], manifest[7114:8003], manifest[8003:])] == [64, 8, 8]
    trainval = ROOT / 'data/trainval_mag.extxyz'
    testfile = ROOT / 'data/test_mag.extxyz'
    assert Path(config['dataset_file_name']).resolve() == trainval
    assert (config['n_train'], config['n_val'], config['train_val_split']) == (7114, 889, 'sequential')
    assert config['spin_length_as_node'] is True
    assert config['lpredict_spin_length'] is False
    assert config['loss_coeffs'] == LOSSES
    assert config['append'] is False and config['dataset'] == 'ase'
    assert config.get('train_idcs') is None and config.get('val_idcs') is None
    assert 'spin_length' not in config['loss_coeffs']

    test_paths = [atoms.info['source_path'] for atoms in iread(testfile, index=':')]
    assert len(test_paths) == 889 and len(set(test_paths)) == 889
    assert not set(test_paths).intersection(row['source_path'] for row in manifest[:8003])

    _set_global_options(config)
    dataset = dataset_from_config(config)
    assert len(dataset) == 8003
    assert key_in_dataset(dataset)
    physical_moments = 0
    zero_moments = 0
    maximum_spin_norm_error = 0.0
    for index, (atoms, graph) in enumerate(zip_longest(iread(trainval, index=':'), dataset)):
        assert atoms is not None and graph is not None, index
        frame = manifest[index]
        assert atoms.info['source_path'] == frame['source_path'], index
        moment = atoms.get_initial_magnetic_moments()
        spin_length = atoms.arrays['spin_length'].reshape(-1)
        np.testing.assert_allclose(np.linalg.norm(moment, axis=1), spin_length / 4, rtol=0, atol=1e-6)
        norm = np.linalg.norm(moment, axis=1, keepdims=True)
        direction = np.divide(moment, norm, out=np.zeros_like(moment), where=norm > 0)
        np.testing.assert_allclose(graph.spin.numpy(), direction.astype(np.float32), rtol=2e-7, atol=1e-7)
        np.testing.assert_allclose(graph.spin_length.numpy().reshape(-1), spin_length, rtol=0, atol=1e-6)
        np.testing.assert_allclose(graph.pos.numpy(), atoms.positions, rtol=0, atol=2e-6)
        np.testing.assert_allclose(graph.cell.numpy().reshape(3, 3), atoms.cell.array, rtol=0, atol=2e-6)
        energy = graph.total_energy.numpy().reshape(-1)
        np.testing.assert_array_equal(energy, np.asarray([atoms.get_potential_energy()], dtype=energy.dtype))
        np.testing.assert_allclose(graph.forces.numpy(), atoms.get_forces(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(graph.stress.numpy().reshape(3, 3), atoms.get_stress(voigt=False), rtol=0, atol=1e-7)
        active_moment = norm.ravel() > 0
        if np.any(active_moment):
            unit_norm = np.linalg.norm(graph.spin.numpy(), axis=1)[active_moment]
            maximum_spin_norm_error = max(maximum_spin_norm_error,
                                          float(np.max(np.abs(unit_norm - 1))))
        physical_moments += int(np.count_nonzero(spin_length))
        zero_moments += int(np.count_nonzero(spin_length == 0))
    assert index + 1 == 8003
    runtime = dict(
        passed=True, job_id=os.environ.get('SLURM_JOB_ID', 'manual-preflight'), checked_trainval_frames=index + 1,
        train_frames=7114, validation_frames=889, held_out_test_frames=889,
        frames_verified_in_source_order=True, held_out_test_excluded=True,
        per_atom_node_input='spin_length in muB, passed directly to energy branch',
        embedding_formula='spin_length in muB, passed directly to the node scalar feature', spin_length_prediction=False,
        spin_length_loss=False, physical_nonzero_moment_atoms=physical_moments,
        zero_moment_atoms=zero_moments, maximum_unit_vector_norm_error=maximum_spin_norm_error,
        structures_for_training=7114, training_supplement_frames=64,
        validation_supplement_frames=8, loss_coefficients=LOSSES,
    )
    (ROOT / 'audit/runtime_input_check.json').write_text(json.dumps(runtime, indent=2))
    print('SPIN_LENGTH_NODE_INPUT_AUDIT_PASSED ' + json.dumps(runtime), flush=True)


def key_in_dataset(dataset):
    return all('spin_length' in dataset[index] for index in (0, 7113, 7114, 8002))


def evaluate_test():
    config = Config.from_file(str(ROOT / 'config.yaml'))
    _set_global_options(config)
    session = ROOT / 'results/Fe_8892_spin_length_node'
    model, resolved = Trainer.load_model_from_training_session(session, device='cuda')
    model.eval()
    assert resolved['spin_length_as_node'] and not resolved['lpredict_spin_length']
    assert 'spin_length' in model.irreps_in
    eval_config = Config.from_file(str(ROOT / 'config.yaml'))
    eval_config['dataset_file_name'] = str(ROOT / 'data/test_mag.extxyz')
    eval_config['dataset_root'] = str(ROOT / 'test_cache')
    dataset = dataset_from_config(eval_config)
    assert len(dataset) == 889
    collate = Collater.for_dataset(dataset).collate
    energy_ref, energy_pred = [], []
    forces_ref, forces_pred = [], []
    stress_ref, stress_pred = [], []
    torch.set_num_threads(4)
    for index, graph in enumerate(dataset):
        batch = collate([graph]).to('cuda')
        fields = AtomicData.to_AtomicDataDict(batch)
        inputs = {name: value for name, value in fields.items()
                  if name not in set(AtomicDataDict.ALL_ENERGY_KEYS)}
        output = model(inputs)
        assert all(torch.isfinite(output[key]).all() for key in ('total_energy', 'forces', 'stress'))
        natoms = int(graph.num_nodes)
        energy_ref.append(float(graph.total_energy.item()) / natoms)
        energy_pred.append(float(output['total_energy'].detach().item()) / natoms)
        forces_ref.append(graph.forces.numpy())
        forces_pred.append(output['forces'].detach().cpu().numpy())
        stress_ref.append(graph.stress.numpy().reshape(3, 3))
        stress_pred.append(output['stress'].detach().cpu().numpy().reshape(3, 3))
        if (index + 1) % 100 == 0:
            print(f'INDEPENDENT_TEST_EVALUATION {index + 1}/889', flush=True)

    er = np.asarray(energy_ref) * 1000
    ep = np.asarray(energy_pred) * 1000
    fr = np.concatenate(forces_ref)
    fp = np.concatenate(forces_pred)
    sr = np.asarray(stress_ref) / 0.006241509074460763  # eV/A^3 -> GPa
    sp = np.asarray(stress_pred) / 0.006241509074460763

    def stats(reference, prediction):
        residual = prediction - reference
        return dict(rmse=float(np.sqrt(np.mean(residual**2))), mae=float(np.mean(np.abs(residual))))

    metrics = dict(
        job_id=os.environ['SLURM_JOB_ID'], training_job=str(session),
        frames=889, atoms=int(len(fr)), uses_spin_length_as_node=True,
        spin_length_prediction=False, spin_length_loss=False,
        energy_meV_per_atom=stats(er, ep), force_eV_per_A=stats(fr, fp),
        stress_GPa_full_9_components=stats(sr, sp),
    )
    np.savez_compressed(ROOT / 'results/independent_test_predictions.npz',
                        energy_ref_meV_atom=er, energy_pred_meV_atom=ep,
                        force_ref=fr, force_pred=fp, stress_ref_GPa=sr, stress_pred_GPa=sp)
    (ROOT / 'results/independent_test_metrics.json').write_text(json.dumps(metrics, indent=2))
    print('INDEPENDENT_TEST_METRICS ' + json.dumps(metrics), flush=True)


def main():
    for package in (nequip, allegro):
        assert Path(package.__file__).resolve().is_relative_to(ROOT / 'source'), package.__file__
    preflight_only = sys.argv[1:] == ['--preflight-only']
    if not preflight_only:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, flush=True)
    else:
        print('DATA PREFLIGHT ONLY. Training is disabled.', flush=True)
    config_path = ROOT / 'config.yaml'
    config = yaml.safe_load(config_path.read_text())
    check_data(config)
    if preflight_only:
        return
    train(args=[str(config_path)])
    evaluate_test()


if __name__ == '__main__':
    main()
