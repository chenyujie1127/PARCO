from dgllife.utils import mol_to_bigraph
import dgl
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem
from tqdm import tqdm
from rdkit.Chem import AllChem, DataStructs
import os
import time
import pickle
import ast
import json
import logging
from collections import defaultdict
import rdkit.Chem.rdchem as rdchem


GLOBAL_N_MAP = {
    'MoleculeNode': 0,
    'ReactantsNode': 1,
    'ProductsNode': 2,
    'AtomNode': 3,
    'MotifNode': 4
}
GLOBAL_REL_MAP = {
    'MoleculeNode::belongs_to::ReactantsNode': 0,
    'MoleculeNode::belongs_to::ProductsNode': 1,
    'AtomNode::bond_connect_SINGLE::AtomNode': 2,
    'AtomNode::bond_connect_DOUBLE::AtomNode': 3,
    'AtomNode::bond_connect_AROMATIC::AtomNode': 4,
    'MotifNode::part_of::MoleculeNode': 5,
    'AtomNode::in_motif::MotifNode': 6,
    'MotifNode::Intra_connected::MotifNode': 7,
    'MotifNode::Inter_connected::MotifNode': 8,
    'MoleculeNode::coexist::MoleculeNode': 9,
    'AtomNode::bond_connect_TRIPLE::AtomNode': 10
}
GLOBAL_LOCK = False

debug_data = False
debug = False

bt_to_electron = {
    Chem.rdchem.BondType.SINGLE: 2,
    Chem.rdchem.BondType.DOUBLE: 4,
    Chem.rdchem.BondType.TRIPLE: 6,
    Chem.rdchem.BondType.AROMATIC: 3
}

print('load mol cache..')
t0 = time.time()
cache_dir = 'dataset/mol_cache'
cache_index = {}
for f in os.listdir(cache_dir):
    if f.endswith(".pkl"):
        path = os.path.join(cache_dir, f)
        with open(path, "rb") as fh:
            chunk = pickle.load(fh)
        cache_index.update(chunk)
t1 = time.time()
print(f'done mol cache! Total load time: {t1 - t0:.2f} seconds')


def smiles_to_mol_set(smiles: str) -> set:
    mols = []
    for s in smiles.split("."):
        mol = Chem.MolFromSmiles(s)
        if mol:
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            smiles_canon = Chem.MolToSmiles(mol, canonical=True)
            mols.append(smiles_canon)
    return set(mols)


def check_rxn_structure_equal(rxn_smi_mapped: str, canonical_rxn: str) -> bool:
    try:
        r1, p1 = rxn_smi_mapped.split(">>")
        r2, p2 = canonical_rxn.split(">>")
        return smiles_to_mol_set(r1) == smiles_to_mol_set(r2) and smiles_to_mol_set(p1) == smiles_to_mol_set(p2)
    except Exception as e:
        print("Error:", e)
        return False


def safe_to_list(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return [""]

    if not isinstance(x, list):
        return [""]

    cleaned = []
    for elem in x:
        if elem is None or (isinstance(elem, float) and np.isnan(elem)):
            continue
        if isinstance(elem, str) and elem.strip() == "":
            continue
        cleaned.append(str(elem).strip())

    return cleaned if cleaned else [""]


def pick_valid_user_id(user_list, user2id):
    if not isinstance(user_list, list) or len(user_list) == 0:
        return 0

    valid = []
    for u in user_list:
        if u is None:
            continue
        u = str(u).strip()
        if u in user2id:
            valid.append(user2id[u])

    if len(valid) == 0:
        return 0

    return np.random.choice(valid)


def save_unique_conditions(database, output_json_path):
    condition_cols = ['catalyst1', 'solvent1', 'solvent2', 'reagent1', 'reagent2']
    condition_dict = {}
    for col in condition_cols:
        unique_values = database[col].dropna().unique().tolist()
        condition_dict[col] = [""] + unique_values

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(condition_dict, f, ensure_ascii=False, indent=4)

    print(f"Save to: {output_json_path}")


def load_dataset(dataset_root, database_fname, use_temperature=False):
    reaction_file = os.path.abspath(os.path.join(dataset_root, "USPTO_condition_weaksupervised.jsonl"))
    with open(reaction_file, 'r', encoding='utf-8') as f:
        reaction_info_list = [json.loads(line) for line in f]
    reaction_info_df = pd.DataFrame(reaction_info_list)
    reaction_info_df = reaction_info_df.drop_duplicates(subset='canonical_rxn', keep='first')
    assert 'canonical_rxn' in reaction_info_df.columns

    csv_fpath = os.path.abspath(os.path.join(dataset_root, database_fname))
    logging.info('Reading database csv from {}...'.format(csv_fpath))
    database = pd.read_csv(csv_fpath)

    database = database.merge(
        reaction_info_df,
        on='canonical_rxn',
        how='left',
        suffixes=('', '_reaction_info')
    )

    mapping_path = "dataset/USPTO_condition_final/linked_data.csv"
    logging.info(f"[prepare_pref_data] load mapping df: {mapping_path}")
    mapping_df = pd.read_csv(mapping_path, sep='\t')

    database['year'] = database['source'].map(dict(zip(mapping_df['source'], mapping_df['year'])))
    database['inventors'] = database['source'].map(dict(zip(mapping_df['source'], mapping_df['inventors'])))
    database['assignees'] = database['source'].map(dict(zip(mapping_df['source'], mapping_df['assignees_orig'])))
    database['pub_date'] = database['source'].map(dict(zip(mapping_df['source'], mapping_df['pub_date'])))

    for col in ['inventors', 'assignees']:
        database[col] = database[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    file_path = os.path.abspath(os.path.join(dataset_root, "condition_split_5_dict_final.json"))
    if not os.path.exists(file_path):
        save_unique_conditions(database, file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    catalyst1 = data['catalyst1']
    solvent1 = data['solvent1']
    solvent2 = data['solvent2']
    reagent1 = data['reagent1']
    reagent2 = data['reagent2']

    catalyst1_to_id = {name: idx for idx, name in enumerate(catalyst1)}
    solvent1_to_id = {name: idx for idx, name in enumerate(solvent1)}
    solvent2_to_id = {name: idx for idx, name in enumerate(solvent2)}
    reagent1_to_id = {name: idx for idx, name in enumerate(reagent1)}
    reagent2_to_id = {name: idx for idx, name in enumerate(reagent2)}

    id_to_catalyst1 = {idx: name for name, idx in catalyst1_to_id.items()}
    id_to_solvent1 = {idx: name for name, idx in solvent1_to_id.items()}
    id_to_solvent2 = {idx: name for name, idx in solvent2_to_id.items()}
    id_to_reagent1 = {idx: name for name, idx in reagent1_to_id.items()}
    id_to_reagent2 = {idx: name for name, idx in reagent2_to_id.items()}

    mapping_dict = {
        'catalyst1': catalyst1_to_id,
        'solvent1': solvent1_to_id,
        'solvent2': solvent2_to_id,
        'reagent1': reagent1_to_id,
        'reagent2': reagent2_to_id
    }

    all_condition_labels_fpath = os.path.join(
        dataset_root, '{}_condition_labels_rcr_5.pkl'.format(database_fname.split('.')[0])
    )

    if not os.path.exists(all_condition_labels_fpath):
        condition_cols = ['catalyst1', 'solvent1', 'solvent2', 'reagent1', 'reagent2']
        all_condition_labels = []
        for _, row in tqdm(database[condition_cols].fillna('').iterrows(), total=len(database)):
            row_ids = [mapping_dict[col].get(row[col], 0) for col in condition_cols]
            all_condition_labels.append(row_ids)
        assert len(database) == len(all_condition_labels)
        with open(all_condition_labels_fpath, 'wb') as f:
            pickle.dump(all_condition_labels, f)
    else:
        print('加载缓存..')
        with open(all_condition_labels_fpath, 'rb') as f:
            all_condition_labels = pickle.load(f)

    assert len(database) == len(all_condition_labels)

    database['condition_labels'] = all_condition_labels
    condition_label_mapping = (id_to_catalyst1, id_to_solvent1, id_to_solvent2, id_to_reagent1, id_to_reagent2)
    return database, condition_label_mapping


def canonicalize_smiles(smiles_list):
    return tuple(
        Chem.MolToSmiles(Chem.MolFromSmiles(smi), canonical=True) if Chem.MolFromSmiles(smi) else smi
        for smi in smiles_list
    )


def normalize_feature(x):
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)


class ReactionGraphDataset(Dataset):
    def __init__(
        self,
        database_df,
        cache_path=None,
        num_feature=256,
        n_map=None,
        rel_map=None,
        update_global=True,
        ib_graph=None,
        dgl_graph=None,
        mode='train',
        device='cuda',
        user_mode='inventor',
        user2id=None
    ):
        global GLOBAL_N_MAP, GLOBAL_REL_MAP, GLOBAL_LOCK
        self.device = device
        self.num_feature = num_feature
        self.n_map = n_map if n_map is not None else GLOBAL_N_MAP
        self.rel_map = rel_map if rel_map is not None else GLOBAL_REL_MAP
        self.update_global = update_global and not GLOBAL_LOCK
        self.cache_index = cache_index

        if debug_data:
            self.data = database_df[database_df['dataset'] == mode][:1000]
        else:
            self.data = database_df[database_df['dataset'] == mode]

        if user_mode == 'inventor':
            self.user_col = 'inventors'
        else:
            self.user_col = 'assignees'

        self.user2id = user2id if user2id is not None else {}
        self.data[self.user_col] = self.data[self.user_col].apply(safe_to_list)

        if mode == 'train':
            self.data[f"{self.user_col}_id"] = self.data[self.user_col].apply(
                lambda lst: [self.user2id.get(str(u).strip(), 0) for u in lst]
            )
        else:
            self.data[f"{self.user_col}_id"] = self.data[self.user_col].apply(
                lambda lst: pick_valid_user_id(lst, self.user2id)
            )

        self.data[['reactant_smiles', 'product_smiles']] = self.data['canonical_rxn'].apply(
            lambda x: pd.Series(self.parse_smiles_column(x))
        )

        self.pfp = []
        self.rfp = []
        self.labels = []
        self.ib_reaction_graphs = []
        self.idx = []
        self.user_ids = []

        self.reaction_graph_cache = {}

        if ib_graph:
            print("Pre-building unique ib graphs...")
            for _, row in tqdm(self.data.iterrows(), total=len(self.data), desc="Building ib_graph cache"):
                reactant = row["reactant_smiles"]
                product = row["product_smiles"]
                reaction_info = {"core": row['core'], "rxn_smi": row['rxn_smi'], "core_edits": row['core_edits']}
                key = row["rxn_smi"]
                g = self.construct_reaction_graph_with_orifeature(reactant, product, reactioninfo=reaction_info)
                if g is not None:
                    self.reaction_graph_cache[key] = g

        if mode == "train":
            self.data = self.data.explode([self.user_col, f"{self.user_col}_id"]).reset_index(drop=True)

        for idx, (_, row) in enumerate(tqdm(self.data.iterrows(), total=len(self.data), desc="Processing Data")):
            labels = row["condition_labels"]
            user_id = row[f"{self.user_col}_id"]
            key = row["rxn_smi"]

            if key not in self.reaction_graph_cache:
                print("Warning: ib_reaction_graph return None")
                continue

            ib_reaction_graph = self.reaction_graph_cache[key]
            self.ib_reaction_graphs.append(ib_reaction_graph)
            self.labels.append(torch.tensor(labels, dtype=torch.float32))
            self.idx.append(torch.tensor(idx, dtype=torch.float32))
            self.user_ids.append(torch.tensor(user_id, dtype=torch.long))

        GLOBAL_LOCK = True

    def parse_smiles_column(self, text):
        reactants, products = text.split(">>")
        return reactants.split("."), products.split(".")

    def get_ring_size_type(self, atom, ring_sizes):
        return [1 if atom.IsInRingSize(size) else 0 for size in ring_sizes]

    def one_of_k_encoding(self, x, allowable_set):
        if x not in allowable_set:
            raise Exception(f"input {x} not in allowable set {allowable_set}")
        return [x == s for s in allowable_set]

    def one_of_k_encoding_unk(self, x, allowable_set):
        if x not in allowable_set:
            x = allowable_set[-1]
        return [x == s for s in allowable_set]

    def atom_features(self, atom, use_chirality=True, explicit_H=True):
        results = self.one_of_k_encoding_unk(
            atom.GetSymbol(),
            ['Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Bi', 'Br', 'C', 'Ca', 'Cd', 'Ce', 'Cl', 'Co', 'Cr', 'Cu', 'F', 'Fe',
             'Ga', 'Gd', 'Ge', 'H', 'Hf', 'Hg', 'I', 'K', 'La', 'Li', 'Mg', 'Mn', 'Mo', 'N', 'Na', 'Ni', 'O', 'Os',
             'P', 'Pb', 'Pd', 'Pt', 'Rb', 'Rh', 'Ru', 'S', 'Sb', 'Se', 'Si', 'Sm', 'Sn', 'Tb', 'Te', 'Ti', 'Tl', 'U',
             'V', 'W', 'Xe', 'Y', 'Zn', 'Zr', 'Other']
        ) + \
        self.one_of_k_encoding_unk(atom.GetDegree(), list(range(0, 11))) + \
        self.one_of_k_encoding_unk(atom.GetFormalCharge(), [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 'Other']) + \
        self.one_of_k_encoding_unk(atom.GetNumRadicalElectrons(), [0, 1, 2, 'Other']) + \
        self.one_of_k_encoding_unk(atom.GetHybridization(), [
            Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
            Chem.rdchem.HybridizationType.SP3D2, 'Other'
        ]) + \
        [atom.GetIsAromatic()] + \
        self.get_ring_size_type(atom, [3, 4, 5, 6, 7, 8])

        if not explicit_H:
            results += self.one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(0, 5)))

        if use_chirality:
            try:
                results += self.one_of_k_encoding_unk(atom.GetProp('_CIPCode'), ['R', 'S'])
            except:
                results += [False, False]
            results += [atom.HasProp('_ChiralityPossible')]

        return np.array(results, dtype=np.float32)

    def bond_features(self, bond, use_chirality=True):
        bt = bond.GetBondType()
        bond_feats = [
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            bond.GetIsConjugated(),
            bond.IsInRing()
        ]
        if use_chirality:
            bond_feats += self.one_of_k_encoding_unk(
                str(bond.GetStereo()),
                ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"]
            )
        return np.array(bond_feats, dtype=np.float32)

    def get_atom_features(self, atom):
        return self.atom_features(atom)

    def get_bond_features(self, bond):
        return self.bond_features(bond)

    def create_rxn_Morgan2FP_separately(self, rsmi, psmi, rxnfpsize=16384, pfpsize=16384, useFeatures=False,
                                        calculate_rfp=True, useChirality=True):
        rsmi = rsmi.encode('utf-8')
        psmi = psmi.encode('utf-8')

        try:
            mol = Chem.MolFromSmiles(rsmi)
        except Exception as e:
            print(e)
            return

        try:
            fp_bit = AllChem.GetMorganFingerprintAsBitVect(
                mol=mol, radius=2, nBits=rxnfpsize, useFeatures=useFeatures, useChirality=useChirality
            )
            fp = np.empty(rxnfpsize, dtype='float32')
            DataStructs.ConvertToNumpyArray(fp_bit, fp)
        except Exception as e:
            print("Cannot build reactant fp due to {}".format(e))
            return
        rfp = fp

        try:
            mol = Chem.MolFromSmiles(psmi)
        except Exception:
            return

        try:
            fp_bit = AllChem.GetMorganFingerprintAsBitVect(
                mol=mol, radius=2, nBits=pfpsize, useFeatures=useFeatures, useChirality=useChirality
            )
            fp = np.empty(pfpsize, dtype='float32')
            DataStructs.ConvertToNumpyArray(fp_bit, fp)
        except Exception as e:
            print("Cannot build product fp due to {}".format(e))
            return

        pfp = fp
        rxnfp = pfp - rfp
        return [pfp, rxnfp]

    def construct_reaction_graph_with_orifeature(self, old_reactant_smiles, old_product_smiles, reactioninfo=None):
        roles = []
        mol_offsets = []
        edge_list = []
        atom_offset = 0
        mol_ids = []
        node_features = []
        bond_features = []
        bond_electrons = []
        lone_pair_electrons = []

        mapnum_to_node_indices = defaultdict(list)

        from rdkit.Chem import GetPeriodicTable
        tbl = Chem.GetPeriodicTable()

        def count_lone_pairs(atom):
            v = tbl.GetNOuterElecs(atom.GetAtomicNum())
            c = atom.GetFormalCharge()
            b = sum([bond.GetBondTypeAsDouble() for bond in atom.GetBonds()])
            h = atom.GetTotalNumHs()
            return v - c - b - h

        rxn_smi = reactioninfo["rxn_smi"]
        reactant_smi, product_smi = rxn_smi.split('>>')
        reactant_smiles, product_smiles = reactant_smi.split("."), product_smi.split(".")

        num_atoms_total = 0
        for i, smi in enumerate(reactant_smiles + product_smiles):
            role = 0 if i < len(reactant_smiles) else 1

            if smi in self.cache_index:
                mol_info = self.cache_index[smi]
                num_atoms = mol_info["num_atoms"]
                num_atoms_total += num_atoms

                feats = mol_info["atom_features"]
                node_features.extend(feats)
                mol_ids.extend([len(mol_offsets)] * num_atoms)
                roles.extend([role] * num_atoms)
                lone_pair_electrons.extend(mol_info["lone_pairs"])

                edges = mol_info["local_edges"] + atom_offset
                edge_list.extend(edges)
                bond_features.extend(mol_info["bond_features"])
                bond_electrons.extend(mol_info["bond_electrons"])

                for mapnum, idx_list in mol_info["mapnum_dict"].items():
                    for idx in idx_list:
                        mapnum_to_node_indices[mapnum].append(atom_offset + idx)

                atom_offset += num_atoms
                mol_offsets.append(atom_offset)
            else:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    from ipdb import set_trace
                    set_trace()

                num_atoms = mol.GetNumAtoms()
                num_atoms_total += num_atoms
                roles.extend([role] * num_atoms)

                for j, atom in enumerate(mol.GetAtoms()):
                    feat = self.get_atom_features(atom)
                    cal_lone_pair = count_lone_pairs(atom)

                    node_features.append(feat)
                    mol_ids.append(len(mol_offsets))
                    lone_pair_electrons.append(cal_lone_pair)

                    if atom.HasProp('molAtomMapNumber'):
                        mapnum = int(atom.GetProp('molAtomMapNumber'))
                        global_idx = atom_offset + j
                        mapnum_to_node_indices[mapnum].append(global_idx)

                for bond in mol.GetBonds():
                    feat = self.get_bond_features(bond)
                    e = bond.GetBondType()
                    start = bond.GetBeginAtomIdx() + atom_offset
                    end = bond.GetEndAtomIdx() + atom_offset
                    edge_list.append((start, end))
                    edge_list.append((end, start))
                    bond_features.append(feat)
                    bond_features.append(feat)
                    bond_electrons.append(bt_to_electron[e])
                    bond_electrons.append(bt_to_electron[e])

                mol_offsets.append(atom_offset)
                atom_offset += num_atoms

        if num_atoms_total == 0 or not edge_list:
            return None

        src, dst = zip(*edge_list)
        dgl_graph = dgl.graph(
            (torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)),
            num_nodes=num_atoms_total
        )

        node_features_tensor = torch.tensor(np.array(node_features), dtype=torch.float32)
        bond_features_tensor = torch.tensor(np.array(bond_features), dtype=torch.float32)
        lone_pair_tensor = torch.tensor(np.array(lone_pair_electrons), dtype=torch.float32)
        bond_electrons_tensor = torch.tensor(np.array(bond_electrons), dtype=torch.float32)
        mol_ids_tensor = torch.tensor(mol_ids, dtype=torch.long)

        reaction_center_label = torch.zeros(num_atoms_total, dtype=torch.float32)
        for mapnum in reactioninfo.get("core", []):
            for idx in mapnum_to_node_indices.get(mapnum, []):
                reaction_center_label[idx] = 1.0

        reaction_center_bonds = set()
        for edit in reactioninfo.get("core_edits", []):
            a1, a2, _, _ = edit.split(":")
            a1, a2 = int(a1), int(a2)
            if a2 == 0:
                continue
            for idx1 in mapnum_to_node_indices.get(a1, []):
                for idx2 in mapnum_to_node_indices.get(a2, []):
                    if roles[idx1] == roles[idx2]:
                        reaction_center_bonds.add(frozenset([idx1, idx2]))

        dgl_graph.ndata['features'] = node_features_tensor
        dgl_graph.ndata['mol_id'] = mol_ids_tensor
        dgl_graph.ndata["role"] = torch.tensor(roles, dtype=torch.long)

        dgl_graph.edata['features'] = bond_features_tensor
        dgl_graph.edata['bond_electron'] = bond_electrons_tensor

        zero_feat = torch.zeros(bond_features_tensor.shape[1])
        dgl_graph = dgl.add_self_loop(
            dgl_graph,
            edge_feat_names=["features", "bond_electron"],
            fill_data={"features": zero_feat, "bond_electron": lone_pair_tensor}
        )

        num_nodes = dgl_graph.num_nodes()
        dgl_graph.edata['bond_electron'][-num_nodes:] = lone_pair_tensor

        num_edges = dgl_graph.num_edges()
        etype = torch.zeros(num_edges, dtype=torch.long)
        etype[-num_nodes:] = 1
        dgl_graph.edata['etype'] = etype

        bond_center_label = torch.zeros(num_edges, dtype=torch.float32)
        src_e, dst_e = dgl_graph.edges()
        for eid in range(num_edges):
            i, j = src_e[eid].item(), dst_e[eid].item()
            if frozenset([i, j]) in reaction_center_bonds:
                bond_center_label[eid] = 1.0

        dgl_graph.ndata['reaction_center'] = reaction_center_label
        dgl_graph.edata['reaction_center'] = bond_center_label
        return dgl_graph

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        ib_graph = self.ib_reaction_graphs[idx] if len(self.ib_reaction_graphs) > 0 else None

        mol_graph = None
        if ib_graph is not None:
            mol_ids = ib_graph.ndata["mol_id"]
            unique_mol_ids = mol_ids.unique()
            mol_graphs = []
            src, dst = ib_graph.edges()
            for mid in unique_mol_ids.tolist():
                node_mask = (mol_ids == mid)
                edge_mask = node_mask[src] & node_mask[dst]
                subg = dgl.edge_subgraph(ib_graph, edge_mask)
                mol_graphs.append(subg)
            mol_graph = dgl.batch(mol_graphs)

        pfp = self.pfp[idx] if len(self.pfp) > 0 else None
        rfp = self.rfp[idx] if len(self.rfp) > 0 else None
        label = self.labels[idx] if len(self.labels) > 0 else None
        user_id = self.user_ids[idx] if len(self.user_ids) > 0 else None

        return ib_graph, mol_graph, pfp, rfp, user_id, label


def collate_fn(batch):
    ib_graphs, mol_graphs, pfps, rfps, user_ids, labels = zip(*batch)

    batched_ib_graphs = None
    if not any(g is None for g in ib_graphs):
        batched_ib_graphs = dgl.batch(ib_graphs)

    batched_mol_graphs = None
    if not any(g is None for g in mol_graphs):
        batched_mol_graphs = dgl.batch(mol_graphs)

    batched_pfps = None
    if not any(x is None for x in pfps):
        batched_pfps = torch.stack(pfps)

    batched_rfps = None
    if not any(x is None for x in rfps):
        batched_rfps = torch.stack(rfps)

    if not any(u is None for u in user_ids):
        batched_user_ids = torch.stack(user_ids).long()
    else:
        batched_user_ids = None

    batched_labels = torch.stack(labels).float()

    return {
        "ib_graphs": batched_ib_graphs,
        "mol_graphs": batched_mol_graphs,
        "pfp": batched_pfps,
        "rfp": batched_rfps,
        "user_ids": batched_user_ids,
        "labels": batched_labels
    }


def get_data_loader(database_df, batch_size=32, shuffle=True, ib_graph=None, dgl_graph=None, mode='train', device=None,
                    user_mode='assignee'):
    if mode != 'train':
        shuffle = False

    inventor_map_path = "dataset/USPTO_condition_final/train_inventor2id.json"
    assignee_map_path = "dataset/USPTO_condition_final/train_assignee2id.json"
    with open(inventor_map_path, 'r', encoding='utf-8') as f:
        inventor2id = json.load(f)
    with open(assignee_map_path, 'r', encoding='utf-8') as f:
        assignee2id = json.load(f)

    user2id = assignee2id if user_mode == 'assignee' else inventor2id
    num_users = len(user2id)

    embedding_map = {}
    embed_file = 'dataset/USPTO_condition_final/deepseekv32_text-embedding-3-small.embeddings.result_train_assignee.processed.20paragraph.jsonl'
    logging.info('Reading database csv from {}...'.format(embed_file))

    with open(embed_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("status") != "success":
                continue
            assignee = item["assignee"]
            embedding = np.array(item["embedding"], dtype=np.float32)
            embedding_map[assignee] = embedding

    all_vecs = np.stack(list(embedding_map.values()), axis=0)
    global_mean = all_vecs.mean(axis=0).astype(np.float32)

    embedding_dim = len(next(iter(embedding_map.values())))
    user_embedding_matrix = np.zeros((num_users, embedding_dim), dtype=np.float32)

    missing = []
    for assignee, idx in assignee2id.items():
        if assignee in embedding_map:
            user_embedding_matrix[idx] = embedding_map[assignee]
        else:
            user_embedding_matrix[idx] = global_mean
            missing.append(assignee)

    missing_ratio = len(missing) / len(assignee2id)
    print(f"Missing assignee embeddings: {len(missing)} ({missing_ratio:.2%})")

    dataset = ReactionGraphDataset(
        database_df,
        ib_graph=ib_graph,
        dgl_graph=dgl_graph,
        mode=mode,
        device=device,
        cache_path=None,
        user_mode=user_mode,
        user2id=user2id
    )

    return user_embedding_matrix, num_users, dataset, DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn
    )