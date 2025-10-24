#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py
# ... (rest of the docstring and imports remain the same) ...
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set
from tqdm import tqdm
import random
import io
import traceback # tracebackを追加して詳細なエラー情報を取得

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule, make_supercell
    from ase.spacegroup import crystal as ase_crystal
    from ase.io import read, write
    from ase.data import covalent_radii, atomic_numbers, reference_states # reference_states を追加
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数 (変更なし)
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
    tqdm.write(log_entry, file=sys.stderr)
    if file_handle:
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# get_geometry_from_atoms 関数 (変更なし)
def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    # ... (function content remains the same) ...
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms):
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        neighbor_indices_with_dist = []
        for i in neighbors:
            dist_vec = atoms.positions[i] - atoms.positions[j]
            dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
            neighbor_indices_with_dist.append((i, np.linalg.norm(dist_vec)))

        neighbor_indices_with_dist.sort(key=lambda x: x[1])
        nearby_neighbors = [idx for idx, dist in neighbor_indices_with_dist[:10]] # 近接10原子に絞る

        if len(nearby_neighbors) < 2:
            continue

        for i_idx, k_idx in combinations(nearby_neighbors, 2):
            try:
                angle = atoms.get_angle(i_idx, j, k_idx, mic=True)
                center_species = symbols[j]
                neighbor_species = sorted([symbols[i_idx], symbols[k_idx]])
                triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
                angles[triplet_name].append(angle)
            except Exception as e_angle:
                # log(f"DEBUG: Could not calculate angle for triplet {i_idx}-{j}-{k_idx}: {e_angle}", "DEBUG")
                continue # エラーが出ても処理を続ける
    return distances, angles

# score_structure 関数 (変更なし)
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str, file_handle=None, relevant_elements: Optional[Set[str]] = None) -> float:
    # ... (function content remains the same) ...
    if len(atoms) == 0:
        return 0.0

    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0
    min_dist_penalty = 0.0
    close_pairs_info = []

    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 50 * (min_allowed_dist - all_dists[i, j])**2
            min_dist_penalty += penalty_value
            close_pairs_info.append(f"  - Atoms {i}({symbols[i]})-{j}({symbols[j]}): dist={all_dists[i, j]:.3f}Å < {min_allowed_dist:.3f}Å (Penalty: {-penalty_value:.2f})")

    if min_dist_penalty > 0:
        penalty_msg = f"Applying penalty {-min_dist_penalty:.2f} for close atoms in structure '{structure_name}':"
        log_level = "WARN" if min_dist_penalty > 10 else "DEBUG"
        log(penalty_msg, level=log_level, file_handle=file_handle)
    score -= min_dist_penalty

    motif_contributions = []
    motifs_found_count = 0
    for motif in target_motifs.get("target_distances", []):
        pair_elements = set(motif["pair"].split('-'))
        if relevant_elements is not None and not pair_elements.issubset(relevant_elements):
            continue
        count = sum(1 for d in distances.get(motif["pair"], []) if motif["range"][0] <= d < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Dist '{motif['pair']}' [{motif['range'][0]:.2f}-{motif['range'][1]:.2f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    for motif in target_motifs.get("target_angles", []):
        triplet_elements = set(motif["triplet"].replace('(','').replace(')','').split('-'))
        if relevant_elements is not None and not triplet_elements.issubset(relevant_elements):
            continue
        count = sum(1 for a in angles.get(motif["triplet"], []) if motif["range"][0] <= a < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Angle '{motif['triplet']}' [{motif['range'][0]:.1f}-{motif['range'][1]:.1f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    final_score = score

    if motifs_found_count > 0:
        log_prefix = f"Motif contributions for '{structure_name}' (found {motifs_found_count} types)"
        if relevant_elements:
             log_prefix += f" (filtered for {relevant_elements})"
        log(log_prefix + f", Final Score={final_score:.4f}:", level="DEBUG", file_handle=file_handle)

    return final_score


# === 構造生成関数 (AttributeError, TypeError 修正) ===
def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond']
    elemental_phases = {}
    crystal_structures_to_try = set(crystal_structures) # Use a set for efficient addition

    for el in species_list:
        try:
            # ★★★ AttributeError 修正: Use direct key access ★★★
            num = atomic_numbers[el]
            # ★★★ AttributeError 修正: Check if num is in reference_states ★★★
            if num in reference_states:
                ref = reference_states[num]
                if ref and ref.get('symmetry'):
                    phase_name = ref['symmetry'].lower()
                    elemental_phases[el] = phase_name
                    # Add potentially valid structures if known to ASE bulk or ase_crystal
                    if phase_name in ['graphite', 'a7', 'a10']: # Add specific known names
                        crystal_structures_to_try.add(phase_name)
            else:
                ref = None
        except KeyError:
             log(f"DEBUG: Element '{el}' not found in ase.data.atomic_numbers or reference_states.", level="DEBUG")
             continue # Skip element if basic data missing


    lattice_constants = np.linspace(2.5, 6.0, 10)
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal_structure_name, element, a in product(crystal_structures_to_try, species_list, lattice_constants):
        try:
            atoms = None
            name_suffix = f"{element}_{crystal_structure_name}_a{a:.2f}"
            log(f"DEBUG: Trying elemental: {name_suffix}", level="DEBUG")
            if crystal_structure_name == 'hcp':
                for ca_ratio in [1.587, 1.633, 1.8]:
                    try:
                        atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                        hcp_name = f"{element}_hcp_a{a:.2f}_ca{ca_ratio:.3f}"
                        if atoms:
                            yield atoms, hcp_name
                            log(f"DEBUG: Successfully generated elemental: {hcp_name}", level="DEBUG")
                    except Exception as e_hcp:
                         log(f"WARN: Failed generating hcp {element} a={a:.2f}, ca={ca_ratio:.3f}: {e_hcp}", level="WARN")
            elif crystal_structure_name == 'a7':
                 try:
                    atoms = ase_crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                    cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                    atoms.set_chemical_symbols([element] * len(atoms))
                    atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True)
                    a7_name = f"{element}_A7_scaled_a{a:.2f}"
                    yield atoms, a7_name
                    log(f"DEBUG: Successfully generated elemental A7: {a7_name}", level="DEBUG")
                 except Exception as e_a7:
                    log(f"WARN: Failed generating A7 {element} scaled_a={a:.2f}: {e_a7}\n{traceback.format_exc()}", level="WARN")
            elif crystal_structure_name == 'a10':
                try:
                    atoms = ase_crystal(element, basis=[(0, 0.75, 0.125)], spacegroup=141,
                                    cellpar=[a, a, a*0.546, 90, 90, 90])
                    a10_name = f"{element}_A10_a{a:.2f}"
                    yield atoms, a10_name
                    log(f"DEBUG: Successfully generated elemental A10: {a10_name}", level="DEBUG")
                except Exception as e_a10:
                    log(f"WARN: Failed generating A10 {element} a={a:.2f}: {e_a10}\n{traceback.format_exc()}", level="WARN")
            else: # fcc, bcc, sc, diamond, graphite, etc.
                atoms = bulk(element, crystalstructure=crystal_structure_name, a=a, cubic=(crystal_structure_name in ['fcc','bcc','sc','diamond']))
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated elemental: {name_suffix}", level="DEBUG")
        except Exception as e:
            # Catch potential errors if bulk doesn't recognize a name added from reference_states
            log(f"WARN: Failed generating elemental {element} {crystal_structure_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue

def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    lattice_constants = np.linspace(3.0, 7.0, 10)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    prototypes_11 = {'rocksalt': True, 'cscl': True, 'zincblende': True, 'wurtzite': False}
    crystal_code_nias = 'B81' # Code for NiAs
    crystal_code_rutile = 'C4' # Code for Rutile
    crystal_code_corundum = 'D51' # Code for Corundum

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # 1:1 化学量論
        for crystal_name, is_cubic in prototypes_11.items():
            try:
                atoms = None
                formula = f'{el1}{el2}'
                name_suffix = f"{formula}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name}): {name_suffix}", level="DEBUG")

                if crystal_name == 'wurtzite':
                    ideal_ca_ratio = np.sqrt(8.0/3.0)
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, c=a*ideal_ca_ratio)
                else:
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, cubic=is_cubic)

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                    if crystal_name != 'cscl':
                         atoms_rev = atoms.copy()
                         atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                         name_rev = f"{el2}{el1}_{crystal_name}_a{a:.2f}"
                         log(f"DEBUG: Trying prototype 1:1 ({crystal_name}) (reversed): {name_rev}", level="DEBUG")
                         yield atoms_rev, name_rev
                         log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}' for {formula}. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue

        # --- NiAs (B81) structure using ase_crystal ---
        crystal_name_orig = 'NiAs'
        try:
            ca_ratio_nias = 1.3
            name_suffix = f"{el1}{el2}_{crystal_code_nias}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            atoms = ase_crystal([el1, el2],
                                basis=[(0, 0, 0), (1/3, 2/3, 1/4)],
                                spacegroup=194,
                                cellpar=[a, a, a * ca_ratio_nias, 90, 90, 120],
                                onduplicates='warn')
            if len(atoms) == 4: atoms.set_chemical_symbols([el1, el1, el2, el2])
            elif len(atoms) == 2: atoms.set_chemical_symbols([el1, el2])
            else: atoms = None

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                name_rev = f"{el2}{el1}_{crystal_code_nias}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal) (reversed): {name_rev}", level="DEBUG")
                atoms_rev = atoms.copy()
                if len(atoms_rev)==4: atoms_rev.set_chemical_symbols([el2, el2, el1, el1])
                elif len(atoms_rev)==2: atoms_rev.set_chemical_symbols([el2, el1])
                yield atoms_rev, name_rev
                log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_nias} ({crystal_name_orig}) {el1}{el2} a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")

        # 1:2 or 2:1 化学量論
        prototypes_12 = ['fluorite'] # Only Fluorite reliably works with bulk by name

        for crystal_name in prototypes_12:
            try:
                # A B2
                stoich = f'{el1}{el2}2'
                name_suffix = f"{stoich}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:2 ({crystal_name}): {name_suffix}", level="DEBUG")
                atoms = bulk(stoich, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

                # A2 B (Anti-Fluorite)
                stoich_rev = f'{el2}{el1}2'
                name_suffix_rev = f"{stoich_rev}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name}): {name_suffix_rev}", level="DEBUG")
                atoms_rev = bulk(stoich_rev, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms_rev:
                    yield atoms_rev, name_suffix_rev
                    log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}'. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue

        # --- Rutile (C4) structure using ase_crystal ---
        crystal_name_orig = 'Rutile'
        try:
            ca_ratio_rutile = 0.644
            rutile_x = 0.305

            # A B2 (el1=A, el2=B)
            stoich = f'{el1}{el2}2'
            name_suffix = f"{stoich}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:2 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            # ★★★ TypeError 修正: Remove sizes keyword ★★★
            atoms = ase_crystal([el1, el2],
                                basis=[(0, 0, 0), (rutile_x, rutile_x, 0)],
                                spacegroup=136,
                                cellpar=[a, a, a * ca_ratio_rutile, 90, 90, 90],
                                onduplicates='warn')
            if len(atoms) == 6:
                symbols_ordered = [''] * 6
                pos = atoms.get_scaled_positions()
                site_2a_found = 0
                site_4f_found = 0
                for i in range(6):
                    if np.allclose(pos[i], [0,0,0], atol=0.01) or np.allclose(pos[i], [0.5,0.5,0.5], atol=0.01):
                        symbols_ordered[i] = el1; site_2a_found += 1
                    elif np.isclose(pos[i][2], 0, atol=0.01) or np.isclose(pos[i][2], 0.5, atol=0.01):
                        symbols_ordered[i] = el2; site_4f_found += 1
                if site_2a_found == 2 and site_4f_found == 4 and all(symbols_ordered):
                     atoms.set_chemical_symbols(symbols_ordered)
                else: atoms.set_chemical_symbols([el1]*2 + [el2]*4)
            else: atoms = None

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

            # A2 B (el2=A, el1=B)
            stoich_rev = f'{el2}{el1}2'
            name_suffix_rev = f"{stoich_rev}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name_orig} via ase_crystal): {name_suffix_rev}", level="DEBUG")
            if atoms: # Reuse structure if first one was created
                atoms_rev = atoms.copy()
                symbols_rev_ordered = [el2 if s == el1 else el1 for s in atoms.get_chemical_symbols()]
                atoms_rev.set_chemical_symbols(symbols_rev_ordered)
                yield atoms_rev, name_suffix_rev
                log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")

        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_rutile} ({crystal_name_orig}) {el1}{el2}2/{el2}{el1}2 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")


        # --- Corundum (D51) structure using ase_crystal ---
        crystal_name_orig = 'Corundum'
        try:
             ca_ratio_corundum = 2.7
             # A2 B3 (el1=A, el2=B)
             stoich = f'{el1}2{el2}3'
             name_suffix = f"{stoich}_{crystal_code_corundum}_a{a:.2f}"
             log(f"DEBUG: Trying prototype 2:3 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
             basis_atoms = [(0, 0, 0.352), (0.306, 0, 0.25)]
             # ★★★ TypeError 修正: Remove sizes keyword ★★★
             atoms = ase_crystal([el1, el2],
                                basis=basis_atoms,
                                spacegroup=167, # R-3c
                                cellpar=[a, a, a * ca_ratio_corundum, 90, 90, 120],
                                onduplicates='warn')

             if len(atoms) == 30: atoms.set_chemical_symbols([el1]*12 + [el2]*18)
             else: atoms = None

             if atoms:
                 yield atoms, name_suffix
                 log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

        except Exception as e:
             log(f"WARN: Failed generating prototype {crystal_code_corundum} ({crystal_name_orig}) {el1}2{el2}3 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")
             pass

# generate_intermetallic_candidates (ASE name fixes applied)
def generate_intermetallic_candidates(species_list: List[str]):
    # ... (function content with L10, L12, heusler, half-heusler attempts remains the same) ...
    """3) 金属間化合物の規則相・ホイスラー群"""
    lattice_constants = np.linspace(3.5, 6.5, 8)
    log("Generating candidates (Intermetallics & Heuslers)...", level="DEBUG")
    # L10, L12 - ASE bulk should support these directly by name
    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            # L10
            try:
                name = f"{el1}{el2}_L10_a{a:.2f}"
                log(f"DEBUG: Trying L10: {name}", level="DEBUG")
                atoms = bulk(f'{el1}{el2}', 'L10', a=a)
                yield atoms, name
                log(f"DEBUG: Successfully generated L10: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L10" in str(ve): log(f"DEBUG: bulk does not recognize 'L10'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L10 {el1}{el2} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L10 {el1}{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            # L12 (A3B)
            try:
                name = f"{el1}3{el2}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12: {name}", level="DEBUG")
                atoms1 = bulk(f'{el1}3{el2}', 'L12', a=a)
                yield atoms1, name
                log(f"DEBUG: Successfully generated L12: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk does not recognize 'L12'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L12 {el1}3{el2} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L12 {el1}3{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            # L12 (B3A)
            try:
                name = f"{el2}3{el1}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12: {name}", level="DEBUG")
                atoms2 = bulk(f'{el2}3{el1}', 'L12', a=a)
                yield atoms2, name
                log(f"DEBUG: Successfully generated L12: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk does not recognize 'L12'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L12 {el2}3{el1} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L12 {el2}3{el1} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")


    # D03, D022, D019 (A3B type) - These might not be supported by bulk
    log(f"DEBUG: Skipping D03, D022, D019 generation (likely require ase_crystal).", level="DEBUG")


    # Heusler (L21, C1b) - These might not be supported by bulk directly
    if len(species_list) >= 3:
        log(f"DEBUG: Generating Heusler candidates for {species_list}...", level="DEBUG")
        heusler_lattice_constants = np.linspace(3.5, 7.5, 10)
        for (el1, el2, el3), a in product(permutations(species_list, 3), heusler_lattice_constants):
            # L21 (Full Heusler, X2YZ)
            try:
                formula = f'{el1}2{el2}{el3}'
                name = f"{formula}_L21_a{a:.2f}"
                log(f"DEBUG: Trying L21: {name}", level="DEBUG")
                atoms = bulk(formula, crystalstructure='heusler', a=a) # Try 'heusler'
                yield atoms, name
                log(f"DEBUG: Successfully generated L21 (using 'heusler'): {name}", level="DEBUG")
            except ValueError as ve:
                 if "Unknown structure" in str(ve): log(f"DEBUG: bulk does not recognize 'L21' or 'heusler'. Skipping L21.", level="DEBUG")
                 else: log(f"WARN: Failed L21: {name}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e_l21:
                log(f"WARN: Failed L21: {name}: {e_l21}\n{traceback.format_exc()}", level="WARN")

            # C1b (Half Heusler, XYZ)
            try:
                formula = f'{el1}{el2}{el3}'
                name = f"{formula}_C1b_a{a:.2f}"
                log(f"DEBUG: Trying C1b: {name}", level="DEBUG")
                atoms = bulk(formula, crystalstructure='half-heusler', a=a) # Try 'half-heusler'
                yield atoms, name
                log(f"DEBUG: Successfully generated C1b (using 'half-heusler'): {name}", level="DEBUG")
            except ValueError as ve:
                 if "Unknown structure" in str(ve): log(f"DEBUG: bulk does not recognize 'C1b' or 'half-heusler'. Skipping C1b.", level="DEBUG")
                 else: log(f"WARN: Failed C1b: {name}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e_c1b:
                log(f"WARN: Failed C1b: {name}: {e_c1b}\n{traceback.format_exc()}", level="WARN")

# generate_tcp_candidates (ASE name fixes applied)
def generate_tcp_candidates(species_list: List[str]):
    # ... (function content with A15 attempt remains the same) ...
    """4) TCP（Frank–Kasper）・関連相"""
    lattice_constants_a = np.linspace(4.0, 9.0, 5)
    log("Generating candidates (TCP Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_a):
        # A15 (Cr3Si type, A3B) - Try 'A15' name
        try:
            name = f"{el1}3{el2}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms1 = bulk(f'{el1}3{el2}', 'A15', a=a)
            yield atoms1, name
            log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e:
             log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        try:
            name = f"{el2}3{el1}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms2 = bulk(f'{el2}3{el1}', 'A15', a=a)
            yield atoms2, name
            log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e:
             log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")


# generate_laves_candidates (ASE name fixes applied)
def generate_laves_candidates(species_list: List[str]):
    # ... (function content with C14, C15 attempts remains the same) ...
    """5) ラーベス相（C14/C15/C36）"""
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Laves Phases, AB2)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        stoich = f'{el1}{el2}2'
        stoich_rev = f'{el2}{el1}2'
        # C14 (Hexagonal) - ASE should support 'C14'
        try:
            name = f"{stoich}_C14_a{a:.2f}"
            log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C14', a=a, c=a*1.633)
            yield atoms, name
            log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich} a={a:.2f}, c={a*1.633:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich} a={a:.2f}, c={a*1.633:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        try:
            name = f"{stoich_rev}_C14_a{a:.2f}"
            log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C14', a=a, c=a*1.633)
            yield atoms_rev, name
            log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}, c={a*1.633:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}, c={a*1.633:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        # C15 (Cubic) - ASE should support 'C15'
        try:
            name = f"{stoich}_C15_a{a:.2f}"
            log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C15', a=a)
            yield atoms, name
            log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        try:
            name = f"{stoich_rev}_C15_a{a:.2f}"
            log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C15', a=a)
            yield atoms_rev, name
            log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")


# generate_doped_alloy_candidates (ASE name fixes applied)
def generate_doped_alloy_candidates(species_list: List[str]):
    # ... (function content with L10, L12 attempts remains the same) ...
    """6) 合金への単一原子ドープ系 (スーパーセルを使用)"""
    base_structures_mono = ['fcc', 'bcc']
    base_structures_binary = ['L10', 'L12'] # Use ASE names
    supercell_matrices = {
        "211": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], "121": [[1, 0, 0], [0, 2, 0], [0, 0, 1]], "112": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        "221": [[2, 0, 0], [0, 2, 0], [0, 0, 1]], "212": [[2, 0, 0], [0, 1, 0], [0, 0, 2]], "122": [[1, 0, 0], [0, 2, 0], [0, 0, 2]],
        "222": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    }
    lattice_constants = np.linspace(2.8, 5.5, 6)
    log("Generating candidates (Single-Doped Alloys)...", level="DEBUG")
    if len(species_list) < 2: return

    # Case 1: 単純金属へのドープ (変更なし)
    for host_element in species_list:
        dopant_elements = [el for el in species_list if el != host_element]
        if not dopant_elements: continue
        for base_crystal, a, dopant_element, (sc_name, sc_matrix) in product(
            base_structures_mono, lattice_constants, dopant_elements, supercell_matrices.items()
        ):
            name = f"{host_element}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
            log(f"DEBUG: Trying doped mono: {name}", level="DEBUG")
            try:
                unit_cell = bulk(host_element, crystalstructure=base_crystal, a=a, cubic=(base_crystal in ['fcc', 'bcc']))
                if not unit_cell: continue
                super_cell = make_supercell(unit_cell, sc_matrix)
                if not super_cell or len(super_cell) == 0: continue
                doped_cell = super_cell.copy()
                doped_site_index = 0
                original_symbol = doped_cell[doped_site_index].symbol
                doped_cell[doped_site_index].symbol = dopant_element
                log(f"DEBUG: Successfully generated doped mono: {name} (replaced {original_symbol} at index {doped_site_index})", level="DEBUG")
                yield doped_cell, name
            except Exception as e:
                log(f"WARN: Failed generating doped mono {name}: {e}\n{traceback.format_exc()}", level="WARN")
                continue

    # Case 2: 二元合金へのドープ
    if len(species_list) >= 3:
        for (el1, el2), base_crystal, a, (sc_name, sc_matrix) in product(
            combinations(species_list, 2), base_structures_binary, lattice_constants, supercell_matrices.items()
        ):
            dopant_elements = [el for el in species_list if el not in [el1, el2]]
            if not dopant_elements: continue
            formulas_to_try = []
            if base_crystal == 'L10': formulas_to_try = [f"{el1}{el2}"]
            elif base_crystal == 'L12': formulas_to_try = [f"{el1}3{el2}", f"{el2}3{el1}"]

            for formula, dopant_element in product(formulas_to_try, dopant_elements):
                name = f"{formula}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
                log(f"DEBUG: Trying doped binary: {name}", level="DEBUG")
                try:
                    unit_cell = bulk(formula, base_crystal, a=a)
                    if not unit_cell:
                        log(f"DEBUG: Failed doped binary {name}: unit cell generation failed for formula {formula}.", level="DEBUG")
                        continue
                    super_cell = make_supercell(unit_cell, sc_matrix)
                    if not super_cell or len(super_cell) == 0:
                        log(f"DEBUG: Failed doped binary {name}: supercell generation failed or empty.", level="DEBUG")
                        continue
                    doped_cell = super_cell.copy()
                    doped_site_index = 0
                    original_symbol = doped_cell[doped_site_index].symbol
                    doped_cell[doped_site_index].symbol = dopant_element
                    final_symbols = doped_cell.get_chemical_symbols()
                    final_composition = {el: final_symbols.count(el) for el in set(final_symbols)}
                    log(f"DEBUG: Successfully generated doped binary: {name} (replaced {original_symbol} at index {doped_site_index}). Final composition: {final_composition}", level="DEBUG")
                    yield doped_cell, name
                except ValueError as ve:
                    if f"Unknown structure: {base_crystal}" in str(ve):
                        log(f"DEBUG: bulk does not recognize '{base_crystal}' for formula {formula}. Skipping doped binary {name}.", level="DEBUG")
                    else:
                        log(f"WARN: Failed generating doped binary {name} (formula {formula}): {ve}\n{traceback.format_exc()}", level="WARN")
                except Exception as e:
                    log(f"WARN: Failed generating doped binary {name} (formula {formula}): {e}\n{traceback.format_exc()}", level="WARN")
                continue


# generate_orthorhombic_candidates (ase_crystal 使用箇所修正)
def generate_orthorhombic_candidates(species_list: List[str]):
    # ... (function content with alpha-U and CrB using ase_crystal remains the same) ...
    """7) 代表的な斜方晶系プロトタイプ構造"""
    lattice_constants_a = np.linspace(3.0, 7.0, 4)
    lattice_constants_b = np.linspace(3.0, 7.0, 4)
    lattice_constants_c = np.linspace(3.0, 7.0, 4)
    log("Generating candidates (Orthorhombic Prototypes)...", level="DEBUG")
    if len(species_list) < 1: return

    # --- α-Uranium (A20, spacegroup 63, Cmcm) ---
    for element, a, b, c in product(species_list, lattice_constants_a, lattice_constants_b, lattice_constants_c):
        name = f"{element}_alphaU_a{a:.2f}_b{b:.2f}_c{c:.2f}"
        log(f"DEBUG: Trying Orthorhombic alpha-U: {name}", level="DEBUG")
        try:
            atoms = ase_crystal(element, basis=[(0, 0.105, 0.25)], spacegroup=63,
                            cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
            if atoms:
                 log(f"DEBUG: Successfully generated alpha-U: {name}", level="DEBUG")
                 yield atoms, name
        except Exception as e:
            log(f"WARN: Failed generating alpha-U {name}: {e}\n{traceback.format_exc()}", level="WARN")

    # --- CrB (B33, spacegroup 63, Cmcm) ---
    if len(species_list) >= 2:
        y_coords = np.linspace(0.1, 0.4, 3)
        for (el1, el2), a, b, c, y1, y2 in product(
            permutations(species_list, 2),
            lattice_constants_a, lattice_constants_b, lattice_constants_c, y_coords, y_coords
        ):
            if abs(y1 - y2) < 0.05: continue
            name = f"{el1}{el2}_CrB_a{a:.2f}_b{b:.2f}_c{c:.2f}_y{y1:.2f}_{y2:.2f}"
            log(f"DEBUG: Trying Orthorhombic CrB: {name}", level="DEBUG")
            try:
                atoms = ase_crystal([el1, el2], basis=[(0, y1, 0.25), (0, y2, 0.25)], spacegroup=63,
                                cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
                if atoms:
                    log(f"DEBUG: Successfully generated CrB: {name}", level="DEBUG")
                    yield atoms, name
            except Exception as e:
                 log(f"WARN: Failed generating CrB {name}: {e}\n{traceback.format_exc()}", level="WARN")


# --- ここまで構造生成関数 ---


# get_covalent_radius 関数 (変更なし)
def get_covalent_radius(symbol: str) -> float:
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2

# build_cluster_from_motifs 関数 (変更なし)
def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    # ... (function content remains the same) ...
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set()

    # 1. 最初のモチーフを配置
    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el = parts[-1]; neighbor_els = sorted(parts[:-1]) # ソートして一意に
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2))

    # 2. 残りのモチーフを追加
    num_placement_attempts = 100
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None
            try:
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue
                    rand_vec /= norm; pos_to_add = anchor_pos + rand_vec * target_dist
                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el = triplet_parts[-1]; neighbor_els = sorted(triplet_parts[:-1]) # ソート
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))
                    if anchor_symbol != center_el: continue
                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5
                        if np.linalg.norm(dist_vec) < cutoff_dist and current_symbols[i] in neighbor_els:
                             potential_neighbors.append(i)
                    if not potential_neighbors: continue
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0])

                    v1 = atoms.positions[neighbor_idx] - anchor_pos
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue

                    v_perp = np.random.randn(3)
                    v_perp -= v_perp.dot(v1 / norm_v1) * (v1 / norm_v1)
                    norm_v_perp = np.linalg.norm(v_perp)
                    if norm_v_perp < 1e-6: continue
                    v_perp /= norm_v_perp

                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol))
                    v_new_dir = (v1 / norm_v1) * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad)
                    v_new = target_dist_new * v_new_dir
                    pos_to_add = anchor_pos + v_new

            except Exception as e_pos:
                 log(f"DEBUG: Error calculating position for motif {motif_id}: {e_pos}\n{traceback.format_exc()}", level="DEBUG")
                 continue

            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                    dist_sq = np.dot(dist_vec, dist_vec)
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2:
                        too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell)
                    added_this_motif = True; break
        if added_this_motif:
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} unique motifs to the initial cluster. Total atoms: {len(atoms)}", level="INFO")
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4])
    if len(atoms) > 1:
        try:
            atoms.calc = LennardJones()
            opt = BFGS(atoms, logfile=None)
            opt.run(fmax=1.0, steps=10)
        except Exception as e_lj_cluster:
            log(f"WARN: LJ pre-relaxation failed for cluster {name}: {e_lj_cluster}", level="WARN")

    return atoms, name


# main 関数 (変更なし)
def main():
    # ... (main function content remains the same) ...
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    args = parser.parse_args()

    score_log_path = args.checkpoint_dir / "template_scores.log"
    saved_files_count = 0

    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        with io.open(score_log_path, 'w', encoding='utf-8') as score_log_file_handle:
            log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle)
            # ... (説明ログは変更なし) ...
            log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
            log("  Score(S) = [ Σ_{m_d ∈ TargetDistances} Count(m_d, S) * Score(m_d)", file_handle=score_log_file_handle)
            log("             + Σ_{m_a ∈ TargetAngles} Count(m_a, S) * Score(m_a) ]", file_handle=score_log_file_handle)
            log("             - Penalty(S)", file_handle=score_log_file_handle)
            # ...

            key_motifs_path = args.checkpoint_dir / "key_motifs.json"
            output_dir = args.checkpoint_dir / "dft_candidates"
            output_dir.mkdir(parents=True, exist_ok=True)
            if not key_motifs_path.exists():
                raise FileNotFoundError(f"key_motifs.json not found in '{args.checkpoint_dir}'. Please run extract_key_motifs.py first.")
            with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)

            config_used_path = args.checkpoint_dir / "config_used.json"
            if not config_used_path.exists():
                raise FileNotFoundError(f"config_used.json not found in '{args.checkpoint_dir}'. Cannot proceed.")
            with open(config_used_path, 'r', encoding='utf-8') as f: config_data = json.load(f)
            SPECIES = config_data.get('SPECIES', [])
            if not SPECIES:
                raise ValueError("SPECIES not defined in config_used.json.")

            required_elements = set()
            for motif in target_motifs.get("target_distances", []):
                elements = motif["pair"].split('-')
                required_elements.update(elements)
            for motif in target_motifs.get("target_angles", []):
                elements = motif["triplet"].replace('(', '').replace(')', '').split('-')
                required_elements.update(elements)
            log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)

            log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

            best_structure_overall, best_score_overall, best_name_overall = None, -np.inf, ""

            candidate_generators = [
                generate_elemental_candidates,
                generate_simple_prototype_candidates,
                generate_intermetallic_candidates,
                generate_tcp_candidates,
                generate_laves_candidates,
                generate_doped_alloy_candidates,
                generate_orthorhombic_candidates,
            ]

            log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)
            total_candidates = 0
            scored_candidates = 0
            for generator_func_ref in candidate_generators:
                generator_name = generator_func_ref.__name__.replace('generate_', '').replace('_candidates', '')
                log(f"  -> Scoring templates from: {generator_name}", "INFO", file_handle=score_log_file_handle)
                pbar_desc = f"Scoring {generator_name}"
                try:
                    candidate_count_in_gen = 0
                    generator_instance = generator_func_ref(SPECIES)
                    for atoms, name in tqdm(generator_instance, desc=pbar_desc, leave=False):
                        if not atoms or len(atoms) == 0: continue
                        candidate_count_in_gen += 1
                        total_candidates += 1
                        structure_elements = set(atoms.get_chemical_symbols())
                        if not required_elements.issubset(structure_elements):
                            score_log_file_handle.write(f"Candidate: {name}, Score: SKIPPED (missing required elements: {required_elements - structure_elements})\n")
                            continue

                        relaxed_atoms = atoms.copy()
                        try:
                            compatible_elements = all(el in atomic_numbers and atomic_numbers[el] in covalent_radii for el in structure_elements)
                            if compatible_elements:
                                relaxed_atoms.calc = LennardJones()
                                uf = ExpCellFilter(relaxed_atoms)
                                opt = BFGS(uf, logfile=None)
                                opt.run(fmax=1.0, steps=15)
                        except Exception as e_relax:
                            relaxed_atoms = atoms

                        score = score_structure(relaxed_atoms, target_motifs, name, file_handle=score_log_file_handle)
                        scored_candidates += 1
                        score_log_file_handle.write(f"Candidate: {name}, Score: {score:.4f}\n")
                        if score > best_score_overall:
                            best_score_overall = score
                            best_structure_overall = relaxed_atoms.copy()
                            best_name_overall = name
                            log(f"  ** New overall best template found: {best_name_overall} (Score: {best_score_overall:.4f}) **", "INFO", file_handle=score_log_file_handle)

                    if candidate_count_in_gen == 0:
                         log(f"  -> No candidates generated by {generator_name}.", "DEBUG", file_handle=score_log_file_handle)
                except Exception as gen_e:
                     log(f"Error during candidate generation for {generator_name}: {gen_e}\n{traceback.format_exc()}", "ERROR", file_handle=score_log_file_handle)
                     continue

            log(f"Finished searching {total_candidates} template structures. Scored {scored_candidates} candidates (containing required elements).", "INFO", file_handle=score_log_file_handle)
            if best_structure_overall:
                log(f"Overall best score from templates: {best_score_overall:.4f} ({best_name_overall})", "INFO", file_handle=score_log_file_handle)
            else:
                log("No suitable template structure found containing all required elements.", "WARN", file_handle=score_log_file_handle)


            # ... (Step 2: Cluster generation - unchanged) ...
            log("Step 2: Building and scoring a direct cluster from key motifs...", "INFO", file_handle=score_log_file_handle)
            all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
            if not all_motifs:
                log("No key motifs found. Cannot generate a cluster.", level="WARN", file_handle=score_log_file_handle)
            else:
                all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
                try:
                    cluster_structure, cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
                    if cluster_structure and len(cluster_structure) > 0:
                        relaxed_cluster = cluster_structure.copy()
                        cluster_score = score_structure(relaxed_cluster, target_motifs, cluster_name, file_handle=score_log_file_handle)
                        log(f"  - Candidate (Cluster): '{cluster_name}', Score: {cluster_score:.4f}", level="INFO", file_handle=score_log_file_handle)
                        score_log_file_handle.write(f"Candidate: {cluster_name}, Score: {cluster_score:.4f}\n")
                        if cluster_score > best_score_overall:
                            best_score_overall = cluster_score
                            best_structure_overall = relaxed_cluster.copy()
                            best_name_overall = cluster_name
                            log(f"  ** New overall best structure found (Cluster): {best_name_overall} (Score: {best_score_overall:.4f}) **", "INFO", file_handle=score_log_file_handle)
                except Exception as e_build_cluster:
                    log(f"Failed to build or score cluster directly: {e_build_cluster}\n{traceback.format_exc()}", level="ERROR", file_handle=score_log_file_handle)

            # ... (Step 3: Finalization and Output - unchanged) ...
            log("Step 3: Finalizing candidate structure(s)...", "INFO", file_handle=score_log_file_handle)

            if best_structure_overall is None:
                log("No suitable surrogate structure could be generated from templates or cluster building.", level="ERROR", file_handle=score_log_file_handle)
            else:
                best_overall_elements = set(best_structure_overall.get_chemical_symbols())
                final_structures_to_save = []

                if required_elements.issubset(best_overall_elements):
                    log(f"Best structure '{best_name_overall}' (Score: {best_score_overall:.4f}) contains all required elements: {required_elements}.", "INFO", file_handle=score_log_file_handle)
                    final_structures_to_save.append((best_structure_overall, best_name_overall, "overall_best"))
                else:
                    log(f"Overall best structure '{best_name_overall}' (Score: {best_score_overall:.4f}) does NOT contain all required elements {required_elements}. Found {best_overall_elements}.", "WARN", file_handle=score_log_file_handle)
                    log("Activating fallback: Searching/Building best structure for each required PAIR.", "WARN", file_handle=score_log_file_handle)
                    required_pairs = set()
                    for motif in target_motifs.get("target_distances", []):
                        pair_tuple = tuple(sorted(motif["pair"].split('-')))
                        if len(pair_tuple) == 2: required_pairs.add(pair_tuple)
                    for motif in target_motifs.get("target_angles", []):
                        elements = motif["triplet"].replace('(','').replace(')','').split('-')
                        center = elements[-1]; neighbors = elements[:-1]
                        if len(neighbors) == 2:
                            required_pairs.add(tuple(sorted([center, neighbors[0]])))
                            required_pairs.add(tuple(sorted([center, neighbors[1]])))
                            required_pairs.add(tuple(sorted([neighbors[0], neighbors[1]])))
                    log(f"Required pairs identified from motifs: {required_pairs}", "INFO", file_handle=score_log_file_handle)

                    for pair in required_pairs:
                        pair_elements = set(pair)
                        log(f"  Searching/Building best structure for pair: {pair[0]}-{pair[1]}...", "INFO", file_handle=score_log_file_handle)
                        best_structure_for_pair, best_score_for_pair, best_name_for_pair = None, -np.inf, ""
                        log(f"    Re-scoring templates containing {pair_elements}...", "DEBUG", file_handle=score_log_file_handle)
                        pair_scored_candidates_template = 0
                        for generator_func_ref_inner in candidate_generators:
                             generator_name_inner = generator_func_ref_inner.__name__.replace('generate_', '').replace('_candidates', '')
                             try:
                                 pbar_desc_pair = f"Re-scoring {generator_name_inner} for {pair[0]}-{pair[1]}"
                                 generator_instance_inner = generator_func_ref_inner(SPECIES)
                                 for atoms_inner, name_inner in tqdm(generator_instance_inner, desc=pbar_desc_pair, leave=False):
                                     if not atoms_inner or len(atoms_inner) == 0: continue
                                     structure_elements_inner = set(atoms_inner.get_chemical_symbols())
                                     if pair_elements.issubset(structure_elements_inner):
                                         relaxed_atoms_inner = atoms_inner.copy()
                                         try:
                                             compatible_elements_inner = all(el in atomic_numbers and atomic_numbers[el] in covalent_radii for el in structure_elements_inner)
                                             if compatible_elements_inner:
                                                 relaxed_atoms_inner.calc = LennardJones()
                                                 uf_inner = ExpCellFilter(relaxed_atoms_inner)
                                                 opt_inner = BFGS(uf_inner, logfile=None)
                                                 opt_inner.run(fmax=1.0, steps=15)
                                         except Exception as e_relax_inner:
                                             relaxed_atoms_inner = atoms_inner
                                         score_inner = score_structure(relaxed_atoms_inner, target_motifs, name_inner, file_handle=score_log_file_handle, relevant_elements=pair_elements)
                                         pair_scored_candidates_template += 1
                                         score_log_file_handle.write(f"Candidate (Pair {pair[0]}-{pair[1]}): {name_inner}, Pair-Score: {score_inner:.4f}\n")
                                         if score_inner > best_score_for_pair:
                                             best_score_for_pair = score_inner
                                             best_structure_for_pair = relaxed_atoms_inner.copy()
                                             best_name_for_pair = name_inner
                             except Exception as gen_e2:
                                 log(f"Error during template re-scoring ({generator_name_inner}) for pair {pair}: {gen_e2}\n{traceback.format_exc()}", "ERROR", file_handle=score_log_file_handle)
                        log(f"    Scored {pair_scored_candidates_template} templates containing pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)

                        pair_motifs = [m for m in all_motifs if set(m.get("pair", m.get("triplet", "")).replace('(','').replace(')','').split('-')).issubset(pair_elements)]
                        pair_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
                        log(f"    Found {len(pair_motifs)} motifs relevant to pair {pair[0]}-{pair[1]}. Top motif score: {pair_motifs[0]['score']:.4f}" if pair_motifs else f"    No motifs found for pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)

                        if pair_motifs:
                            try:
                                cluster_structure_pair, cluster_name_pair_base = build_cluster_from_motifs(pair_motifs[:5], max_atoms=20)
                                if cluster_structure_pair and len(cluster_structure_pair) > 0:
                                    cluster_name_pair = f"cluster_{pair[0]}-{pair[1]}_{cluster_name_pair_base}"
                                    relaxed_cluster_pair = cluster_structure_pair.copy()
                                    cluster_score_pair = score_structure(relaxed_cluster_pair, target_motifs, cluster_name_pair, file_handle=score_log_file_handle, relevant_elements=pair_elements)
                                    log(f"    Built cluster for pair {pair[0]}-{pair[1]}: '{cluster_name_pair}', Pair-Specific Score: {cluster_score_pair:.4f}", "DEBUG", file_handle=score_log_file_handle)
                                    score_log_file_handle.write(f"Candidate (Pair Cluster {pair[0]}-{pair[1]}): {cluster_name_pair}, Pair-Score: {cluster_score_pair:.4f}\n")
                                    if cluster_score_pair > best_score_for_pair:
                                        best_score_for_pair = cluster_score_pair
                                        best_structure_for_pair = relaxed_cluster_pair.copy()
                                        best_name_for_pair = cluster_name_pair
                                        log(f"      Cluster is the new best for pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)
                            except Exception as e_cluster_pair:
                                log(f"Failed to build cluster for pair {pair}: {e_cluster_pair}\n{traceback.format_exc()}", level="ERROR", file_handle=score_log_file_handle)

                        if best_structure_for_pair is not None:
                            log(f"  Selected best for pair {pair[0]}-{pair[1]}: '{best_name_for_pair}' (Pair-Specific Score: {best_score_for_pair:.4f})", "INFO", file_handle=score_log_file_handle)
                            safe_best_name = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in best_name_for_pair)[:50]
                            final_structures_to_save.append((best_structure_for_pair, f"{pair[0]}-{pair[1]}_{safe_best_name}", f"best_for_pair_{pair[0]}-{pair[1]}"))
                        else:
                            log(f"  Could not find or build a suitable structure for pair: {pair[0]}-{pair[1]}", "WARN", file_handle=score_log_file_handle)

                if not final_structures_to_save:
                     log("No final structures selected for saving (including fallback pairs).", level="ERROR", file_handle=score_log_file_handle)
                else:
                    log(f"Attempting to save {len(final_structures_to_save)} final structure(s)...", "INFO", file_handle=score_log_file_handle)
                    for final_atoms, final_name, reason in final_structures_to_save:
                        safe_final_name = "".join(c if c.isalnum() or c in ['-', '_', '.'] else '_' for c in final_name).replace('..','_')[:100]
                        output_poscar_path = output_dir / f"best_surrogate_{safe_final_name}.poscar"
                        try:
                            all_dists = final_atoms.get_all_distances(mic=True); symbols = final_atoms.get_chemical_symbols(); too_close = False
                            for i, j in combinations(range(len(final_atoms)), 2):
                                min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.80
                                if all_dists[i, j] < min_allowed_dist:
                                    warn_msg = f"Warning: Atoms {i}({symbols[i]})-{j}({symbols[j]}) are very close ({all_dists[i, j]:.3f} Å, threshold={min_allowed_dist:.3f}Å) in the final structure '{safe_final_name}'. DFT relaxation might fail or require careful setup."
                                    log(warn_msg, level="WARN", file_handle=score_log_file_handle); too_close = True
                            write(output_poscar_path, final_atoms, format='vasp', vasp5=True, sort=True, direct=True)
                            log(f"Saved best surrogate structure ({reason}) to: {output_poscar_path}", file_handle=score_log_file_handle)
                            print(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2 or 3) on:\n{output_poscar_path.resolve()}\n")
                            score_log_file_handle.write(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2 or 3) on:\n{output_poscar_path.resolve()}\n")
                            if too_close:
                                 warn_msg = ">>>> Warning: The generated structure contains atoms that are very close. Consider adjusting relaxation parameters (e.g., smaller POTIM, ISIF=2) or manually inspecting the structure before running DFT.\n"
                                 print(warn_msg)
                                 score_log_file_handle.write(warn_msg)
                            saved_files_count += 1
                        except Exception as e_write:
                            log(f"Error saving POSCAR file for '{safe_final_name}': {e_write}\n{traceback.format_exc()}", level="ERROR", file_handle=score_log_file_handle)

            if saved_files_count == 0:
                log("No POSCAR files were saved successfully.", level="ERROR", file_handle=score_log_file_handle)

        log(f"Score log saved to {score_log_path}")

    except (IOError, FileNotFoundError, ValueError) as e_setup:
        log(f"An error occurred during setup or processing: {e_setup}", level="ERROR")
        sys.exit(1)
    except Exception as e_unexpected:
        log(f"An unexpected error occurred: {e_unexpected}\n{traceback.format_exc()}", level="ERROR")
        sys.exit(1)

    if saved_files_count == 0:
         log("Script finished, but no POSCAR files were saved.", level="ERROR")
         sys.exit(1)

if __name__ == '__main__':
    main()