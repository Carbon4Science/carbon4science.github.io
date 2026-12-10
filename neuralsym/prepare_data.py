"""
Data preparation for NeuralSym FORWARD reaction prediction.

Key difference from retrosynthesis version:
  - Fingerprints are computed from REACTANTS (left side of >>)
  - Templates are stored in FORWARD direction: r_temp >> p_temp
  - At inference, templates are applied to reactants to predict products

Pipeline:
  1. gen_reactant_fps:   reactant SMILES -> Morgan FP (1M dims)
  2. variance_cutoff:    1M dims -> 32,681 dims (log + variance filter)
  3. get_train_templates: extract forward templates (r_temp >> p_temp)
  4. match_templates:    assign template index labels to each reaction
"""

import csv
import pickle
import sys
import logging
import argparse
import os
import numpy as np
import rdkit
import scipy
import multiprocessing

from functools import partial
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple, Union
from scipy import sparse
from tqdm import tqdm

from rdkit import RDLogger
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdchiral.main import rdchiralReaction, rdchiralReactants, rdchiralRun
from rdchiral.template_extractor import extract_from_reaction

sparse_fp = scipy.sparse.csr_matrix

def mol_smi_to_count_fp(
    mol_smi: str, radius: int = 2, fp_size: int = 32681, dtype: str = "int32"
) -> scipy.sparse.csr_matrix:
    try:
        fp_gen = GetMorganGenerator(
            radius=radius, useCountSimulation=True, includeChirality=True, fpSize=fp_size
        )
    except TypeError:
        fp_gen = GetMorganGenerator(
            radius=radius, countSimulation=True, includeChirality=True, fpSize=fp_size
        )
    mol = Chem.MolFromSmiles(mol_smi)
    uint_count_fp = fp_gen.GetCountFingerprint(mol)
    count_fp = np.empty((1, fp_size), dtype=dtype)
    DataStructs.ConvertToNumpyArray(uint_count_fp, count_fp)
    return sparse.csr_matrix(count_fp, dtype=dtype)

def gen_reactant_fps_helper(args, rxn_smi):
    """Extract REACTANT fingerprint (left side of >>) for forward prediction."""
    rct_smi_map = rxn_smi.split('>>')[0]
    rct_mol = Chem.MolFromSmiles(rct_smi_map)
    [atom.ClearProp('molAtomMapNumber') for atom in rct_mol.GetAtoms()]
    rct_smi_nomap = Chem.MolToSmiles(rct_mol, True)
    # Double canonicalization for stereochem consistency
    rct_smi_nomap = Chem.MolToSmiles(Chem.MolFromSmiles(rct_smi_nomap), True)

    rct_fp = mol_smi_to_count_fp(rct_smi_nomap, args.radius, args.fp_size)
    return rct_smi_nomap, rct_fp

def gen_reactant_fps(args):
    """Generate reactant fingerprints for all phases."""
    for phase in ['train', 'valid', 'test']:
        logging.info(f'Processing {phase}')

        with open(args.data_folder / f'{args.rxnsmi_file_prefix}_{phase}.pickle', 'rb') as f:
            clean_rxnsmi_phase = pickle.load(f)

        num_cores = len(os.sched_getaffinity(0))
        logging.info(f'Parallelizing over {num_cores} cores')
        pool = multiprocessing.Pool(num_cores)

        phase_rct_smi_nomap = []
        phase_rxn_rct_fps = []
        gen_rct_fps_partial = partial(gen_reactant_fps_helper, args)
        for result in tqdm(pool.imap(gen_rct_fps_partial, clean_rxnsmi_phase),
                            total=len(clean_rxnsmi_phase), desc='Processing rxn_smi'):
            rct_smi_nomap, rct_fp = result
            phase_rct_smi_nomap.append(rct_smi_nomap)
            phase_rxn_rct_fps.append(rct_fp)

        phase_rxn_rct_fps = sparse.vstack(phase_rxn_rct_fps)
        sparse.save_npz(
            args.data_folder / f"{args.output_file_prefix}_rct_fps_{phase}.npz",
            phase_rxn_rct_fps
        )

        with open(args.data_folder / f"{args.output_file_prefix}_to_{args.final_fp_size}_rct_smis_nomap_{phase}.smi", 'wb') as f:
            pickle.dump(phase_rct_smi_nomap, f, protocol=4)

def log_row(row):
    return sparse.csr_matrix(np.log(row.toarray() + 1))

def var_col(col):
    return np.var(col.toarray())

def variance_cutoff(args):
    """Variance-based feature reduction on reactant fingerprints."""
    for phase in ['train', 'valid', 'test']:
        rct_fps = sparse.load_npz(args.data_folder / f"{args.output_file_prefix}_rct_fps_{phase}.npz")

        num_cores = len(os.sched_getaffinity(0))
        logging.info(f'Parallelizing over {num_cores} cores')
        pool = multiprocessing.Pool(num_cores)

        logged = []
        for result in tqdm(pool.imap(log_row, rct_fps),
                       total=rct_fps.shape[0], desc='Taking log(x+1)'):
            logged.append(result)
        logged = sparse.vstack(logged)

        logged = logged.transpose()

        if phase == 'train':
            vars = []
            for result in tqdm(pool.imap(var_col, logged),
                       total=logged.shape[0], desc='Collecting fingerprint values by indices'):
                vars.append(result)
            indices_ordered = list(range(logged.shape[0]))
            indices_ordered.sort(key=lambda x: vars[x], reverse=True)

        indices_np = np.array(indices_ordered[:args.final_fp_size])
        np.savetxt(args.data_folder / 'variance_indices.txt', indices_np)

        logged = logged.transpose()
        thresholded = []
        for row_idx in tqdm(range(logged.shape[0]), desc='Building thresholded fingerprints'):
            thresholded.append(
                logged[row_idx, indices_ordered[:args.final_fp_size]]
            )
        thresholded = sparse.vstack(thresholded)
        sparse.save_npz(
            args.data_folder / f"{args.output_file_prefix}_to_{args.final_fp_size}_rct_fps_{phase}.npz",
            thresholded
        )


def get_tpl(task):
    idx, react, prod = task
    reaction = {'_id': idx, 'reactants': react, 'products': prod}
    template = extract_from_reaction(reaction)
    return idx, template

def cano_smarts(smarts):
    tmp = Chem.MolFromSmarts(smarts)
    if tmp is None:
        logging.info(f'Could not parse {smarts}')
        return smarts
    cano = Chem.MolToSmarts(tmp)
    if '[[se]]' in cano:
        cano = smarts
    return cano

def get_train_templates(args):
    """Extract templates in FORWARD direction: r_temp >> p_temp."""
    logging.info('Extracting forward templates from training data')
    phase = 'train'
    with open(args.data_folder / f'{args.rxnsmi_file_prefix}_{phase}.pickle', 'rb') as f:
        clean_rxnsmi_phase = pickle.load(f)

    templates = {}
    rxns = []
    for idx, rxn_smi in enumerate(clean_rxnsmi_phase):
        r = rxn_smi.split('>>')[0]
        p = rxn_smi.split('>>')[-1]
        rxns.append((idx, r, p))
    logging.info(f'Total training rxns: {len(rxns)}')

    num_cores = len(os.sched_getaffinity(0))
    logging.info(f'Parallelizing over {num_cores} cores')
    pool = multiprocessing.Pool(num_cores)
    invalid_temp = 0
    for result in tqdm(pool.imap_unordered(get_tpl, rxns),
                        total=len(rxns)):
        idx, template = result
        if 'reaction_smarts' not in template:
            invalid_temp += 1
            logging.info(f'At {idx}, could not extract template')
            continue

        # RDChiral extracts as: p_temp >> r_temp
        # For FORWARD prediction, we flip to: r_temp >> p_temp
        p_temp = cano_smarts(template['products'])
        r_temp = cano_smarts(template['reactants'])
        forward_temp = r_temp + '>>' + p_temp  # FORWARD direction

        if forward_temp not in templates:
            templates[forward_temp] = 1
        else:
            templates[forward_temp] += 1

    logging.info(f'No of rxn where template extraction failed: {invalid_temp}')

    templates = sorted(templates.items(), key=lambda x: x[1], reverse=True)
    templates = ['{}: {}\n'.format(p[0], p[1]) for p in templates]
    with open(args.data_folder / args.templates_file, 'w') as f:
        f.writelines(templates)

def get_template_idx(temps_dict, task):
    rxn_idx, r, p = task
    rxn_idx, rxn_template = get_tpl(task)

    if 'reaction_smarts' not in rxn_template:
        return rxn_idx, -1

    # Flip to forward direction: r_temp >> p_temp
    p_temp = cano_smarts(rxn_template['products'])
    r_temp = cano_smarts(rxn_template['reactants'])
    forward_temp = r_temp + '>>' + p_temp

    if forward_temp in temps_dict:
        return rxn_idx, temps_dict[forward_temp]
    else:
        return rxn_idx, len(temps_dict)

def get_template_idx_and_product(temps_dict, task):
    """Extract the template label and unmapped product in the same worker.

    Product canonicalization is RDKit-bound work.  Keeping it in the parent
    process made the template matching phase effectively single-threaded.
    """
    rxn_idx, _, prod_smi_map = task
    _, template_idx = get_template_idx(temps_dict, task)

    prod_mol = Chem.MolFromSmiles(prod_smi_map)
    [atom.ClearProp('molAtomMapNumber') for atom in prod_mol.GetAtoms()]
    prod_smi_nomap = Chem.MolToSmiles(prod_mol, True)
    prod_smi_nomap = Chem.MolToSmiles(Chem.MolFromSmiles(prod_smi_nomap), True)
    return rxn_idx, template_idx, prod_smi_nomap

def match_templates(args):
    logging.info(f'Loading templates from file: {args.templates_file}')
    with open(args.data_folder / args.templates_file, 'r') as f:
        lines = f.readlines()
    temps_filtered = []
    temps_dict = {}
    temps_idx = 0
    for l in lines:
        pa, cnt = l.strip().split(': ')
        if int(cnt) >= args.min_freq:
            temps_filtered.append(pa)
            temps_dict[pa] = temps_idx
            temps_idx += 1
    logging.info(f'Total number of template patterns: {len(temps_filtered)}')

    logging.info('Matching against extracted templates')
    for phase in ['train', 'valid', 'test']:
        logging.info(f'Processing {phase}')
        with open(args.data_folder / f"{args.output_file_prefix}_rct_smis_nomap_{phase}.smi", 'rb') as f:
            phase_rct_smi_nomap = pickle.load(f)
        with open(args.data_folder / f'{args.rxnsmi_file_prefix}_{phase}.pickle', 'rb') as f:
            clean_rxnsmi_phase = pickle.load(f)

        tasks = []
        for idx, rxn_smi in tqdm(enumerate(clean_rxnsmi_phase), desc='Building tasks', total=len(clean_rxnsmi_phase)):
            r = rxn_smi.split('>>')[0]
            p = rxn_smi.split('>>')[1]
            tasks.append((idx, r, p))

        num_cores = len(os.sched_getaffinity(0))
        logging.info(f'Parallelizing over {num_cores} cores')
        # CSV columns: rxn_idx, rct_smi, prod_smi, temp_idx, template
        col_names = ['rxn_idx', 'rct_smi', 'prod_smi', 'temp_idx', 'template']
        labels = np.empty(len(tasks), dtype=np.int64)
        found = 0
        get_template_partial = partial(get_template_idx_and_product, temps_dict)
        csv_path = args.data_folder / f"{args.output_file_prefix}_csv_{phase}.csv"
        with multiprocessing.Pool(num_cores) as pool, open(csv_path, 'w') as out_csv:
            writer = csv.writer(out_csv)
            writer.writerow(col_names)
            for rxn_idx, template_idx, prod_smi_nomap in tqdm(
                    pool.imap_unordered(get_template_partial, tasks, chunksize=100),
                    total=len(tasks)):
                template = temps_filtered[template_idx] if template_idx != len(temps_filtered) else ''
                writer.writerow([
                    rxn_idx,
                    phase_rct_smi_nomap[rxn_idx],
                    prod_smi_nomap,
                    template,
                    template_idx,
                ])
                labels[rxn_idx] = template_idx
                found += (template_idx != len(temps_filtered))

        logging.info(f'Template coverage: {found / len(tasks) * 100:.2f}%')
        np.save(
            args.data_folder / f"{args.output_file_prefix}_labels_{phase}",
            labels
        )

def parse_args():
    parser = argparse.ArgumentParser("prepare_data.py")
    parser.add_argument("--log_file", help="log_file", type=str, default="prepare_data")
    parser.add_argument("--data_folder", help="Path to data folder", type=str,
                        default=None)
    parser.add_argument("--rxnsmi_file_prefix", help="Prefix of the 3 pickle files containing reaction SMILES", type=str,
                        default='480k_clean_rxnsmi_noreagent_allmapped_canon')
    parser.add_argument("--output_file_prefix", help="Prefix of output files",
                        type=str)
    parser.add_argument("--templates_file", help="Filename of forward templates",
                        type=str, default='480k_forward_training_templates')

    parser.add_argument("--min_freq", help="Minimum frequency of template", type=int, default=1)
    parser.add_argument("--radius", help="Fingerprint radius", type=int, default=2)
    parser.add_argument("--fp_size", help="Fingerprint size", type=int, default=1000000)
    parser.add_argument("--final_fp_size", help="Final fingerprint size after variance cutoff", type=int, default=32681)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    RDLogger.DisableLog("rdApp.warning")
    os.makedirs("./logs", exist_ok=True)
    dt = datetime.strftime(datetime.now(), "%y%m%d-%H%Mh")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(f"./logs/{args.log_file}.{dt}")
    fh.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(sh)

    if args.data_folder is None:
        args.data_folder = Path(__file__).resolve().parents[0] / 'data'
    else:
        args.data_folder = Path(args.data_folder)

    if args.output_file_prefix is None:
        args.output_file_prefix = f'480k_{args.fp_size}dim_{args.radius}rad'

    logging.info(args)

    if not (args.data_folder / f"{args.output_file_prefix}_rct_fps_valid.npz").exists():
        gen_reactant_fps(args)
    if not (args.data_folder / f"{args.output_file_prefix}_to_{args.final_fp_size}_rct_fps_valid.npz").exists():
        variance_cutoff(args)

    args.output_file_prefix = f'{args.output_file_prefix}_to_{args.final_fp_size}'
    if not (args.data_folder / args.templates_file).exists():
        get_train_templates(args)
    if not (args.data_folder / f"{args.output_file_prefix}_csv_train.csv").exists():
        match_templates(args)

    logging.info('Done!')
