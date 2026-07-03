import torch
import torch.optim as optim
import torch.nn as nn
from datetime import datetime
from dataset import get_data_loader, load_dataset
from model.model_pref_multiInterest import ReactionConditionPredictor
import time
from utils.loss_utils import FocalLoss
import argparse
from tqdm import tqdm
import numpy as np
import pandas as pd
import os
from utils.loss_utils import Regularization
import random
import dgl
from collections import deque
import torch.nn.functional as F
import logging

logging.getLogger('PIL').setLevel(logging.WARNING)

debug = False


def logging_config(folder=None, name=None,
                   level=logging.DEBUG,
                   console_level=logging.DEBUG,
                   no_console=True):
    if not os.path.exists(folder):
        os.makedirs(folder)
    for handler in logging.root.handlers:
        logging.root.removeHandler(handler)
    logging.root.handlers = []
    logpath = os.path.join(folder, name + ".txt")
    logging.info("All logs will be saved to %s" % logpath)

    logging.root.setLevel(level)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logfile = logging.FileHandler(logpath)
    logfile.setLevel(level)
    logfile.setFormatter(formatter)
    logging.root.addHandler(logfile)

    if not no_console:
        logconsole = logging.StreamHandler()
        logconsole.setLevel(console_level)
        logconsole.setFormatter(formatter)
        logging.root.addHandler(logconsole)
    return folder


def train(model, dataloader, optimizer, device, scheduler=None, reg=None, pretrain_embed=None):
    model.train()
    model.decoder.not_softmax_out = True
    total_loss = 0
    progress_bar = tqdm(dataloader, total=len(dataloader), desc="Training", leave=False)

    task_losses = {
        'loss_catalyst1': 0.0,
        'loss_solvent1': 0.0,
        'loss_solvent2': 0.0,
        'loss_reagent1': 0.0,
        'loss_reagent2': 0.0,
    }

    for batch_idx, batch in enumerate(progress_bar):
        batch_ib_graphs = batch["ib_graphs"]
        batch_mol_graphs = batch["mol_graphs"]
        batch_pfp = batch["pfp"]
        batch_rfp = batch["rfp"]
        batch_user_ids = batch["user_ids"]
        batch_labels = batch["labels"]

        if batch_ib_graphs is not None:
            batch_ib_graphs = batch_ib_graphs.to(device)
            node_features = batch_ib_graphs.ndata["features"].to(device)
        else:
            node_features = None

        if batch_mol_graphs is not None:
            batch_mol_graphs = batch_mol_graphs.to(device)

        if batch_pfp is not None:
            batch_pfp = batch_pfp.to(device)

        if batch_rfp is not None:
            batch_rfp = batch_rfp.to(device)

        if batch_labels is not None:
            batch_labels = batch_labels.long().to(device)

        if batch_user_ids is not None:
            batch_user_ids = batch_user_ids.to(device)

        if pretrain_embed is not None:
            text_emb = pretrain_embed.to(device)

        node_types = None
        edge_types = None

        optimizer.zero_grad()

        logits, aux_loss = model(
            batch_ib_graphs,
            node_features,
            batch_labels,
            node_types,
            edge_types,
            pfp=batch_pfp,
            rfp=batch_rfp,
            product_graph=batch_mol_graphs,
            user_ids=batch_user_ids,
            text_emb=text_emb,
        )

        loss, loss_dict = model.compute_loss(logits, batch_labels, return_detail=True)

        lambda_aux = 0.5
        loss += lambda_aux * aux_loss

        if reg is not None:
            loss += reg(model)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if scheduler is not None:
            current_lr = scheduler.optimizer.param_groups[0]['lr']
        else:
            current_lr = optimizer.param_groups[0]['lr']

        c1_loss = loss_dict['loss_catalyst1'].item()
        s1_loss = loss_dict['loss_solvent1'].item()
        s2_loss = loss_dict['loss_solvent2'].item()
        r1_loss = loss_dict['loss_reagent1'].item()
        r2_loss = loss_dict['loss_reagent2'].item()
        loss_dict['aux_loss'] = aux_loss

        progress_bar.set_postfix({
            "Batch Loss": f"{loss.item():.4f}",
            "Avg Loss": f"{total_loss / (batch_idx + 1):.4f}",
            "C1": f"{c1_loss:.3f}",
            "S1": f"{s1_loss:.3f}",
            "S2": f"{s2_loss:.3f}",
            "R1": f"{r1_loss:.3f}",
            "R2": f"{r2_loss:.3f}",
            "LR": f"{current_lr:.2e}",
        })

        for key in task_losses:
            task_losses[key] += loss_dict[key].item()

    avg_task_losses = {k: v / len(dataloader) for k, v in task_losses.items()}
    return total_loss / len(dataloader), avg_task_losses


def validate(model, dataloader, device, reg=None, pretrain_embed=None):
    model.eval()
    model.decoder.not_softmax_out = True
    total_loss = 0
    top1_hit_total = 0
    total_samples = 0

    progress_bar = tqdm(dataloader, total=len(dataloader), desc="Validating", leave=False)

    with torch.no_grad():
        for batch_idx, batch in enumerate(progress_bar):
            batch_ib_graphs = batch["ib_graphs"]
            batch_mol_graphs = batch["mol_graphs"]
            batch_pfp = batch["pfp"]
            batch_rfp = batch["rfp"]
            batch_user_ids = batch["user_ids"]
            batch_labels = batch["labels"]

            if batch_ib_graphs is not None:
                batch_ib_graphs = batch_ib_graphs.to(device)
                node_features = batch_ib_graphs.ndata["features"].to(device)
            else:
                node_features = None

            if batch_mol_graphs is not None:
                batch_mol_graphs = batch_mol_graphs.to(device)

            if batch_pfp is not None:
                batch_pfp = batch_pfp.to(device)

            if batch_rfp is not None:
                batch_rfp = batch_rfp.to(device)

            if batch_labels is not None:
                batch_labels = batch_labels.long().to(device)

            if batch_user_ids is not None:
                batch_user_ids = batch_user_ids.to(device)

            if pretrain_embed is not None:
                text_emb = pretrain_embed.to(device)

            node_types = None
            edge_types = None

            logits, aux_loss = model(
                batch_ib_graphs,
                node_features,
                batch_labels,
                node_types,
                edge_types,
                pfp=batch_pfp,
                rfp=batch_rfp,
                product_graph=batch_mol_graphs,
                user_ids=batch_user_ids,
                text_emb=text_emb,
            )

            loss, loss_dict = model.compute_loss(logits, batch_labels, return_detail=True)

            lambda_aux = 0.5
            loss += lambda_aux * aux_loss

            if reg is not None:
                loss += reg(model)

            total_loss += loss.item()

            pred = torch.stack([
                torch.argmax(F.softmax(logits['catalyst1'], dim=1), dim=-1),
                torch.argmax(F.softmax(logits['solvent1'], dim=1), dim=-1),
                torch.argmax(F.softmax(logits['solvent2'], dim=1), dim=-1),
                torch.argmax(F.softmax(logits['reagent1'], dim=1), dim=-1),
                torch.argmax(F.softmax(logits['reagent2'], dim=1), dim=-1),
            ], dim=1)

            hit_mask = (pred == batch_labels)
            overall_hit = (hit_mask.sum(dim=1) == hit_mask.size(1)).sum().item()
            top1_hit_total += overall_hit
            total_samples += batch_labels.size(0)

            progress_bar.set_postfix({
                "Batch Loss": f"{loss.item():.4f}",
                "Avg Loss": f"{total_loss / (batch_idx + 1):.4f}",
                "RC loss": f"{aux_loss:.3f}",
                "C1": f"{loss_dict['loss_catalyst1'].item():.3f}",
                "S1": f"{loss_dict['loss_solvent1'].item():.3f}",
                "S2": f"{loss_dict['loss_solvent2'].item():.3f}",
                "R1": f"{loss_dict['loss_reagent1'].item():.3f}",
                "R2": f"{loss_dict['loss_reagent2'].item():.3f}",
            })

    overall_top1 = top1_hit_total / total_samples
    return total_loss / len(dataloader), overall_top1


def idx2condition(idx, condition_label_mapping):
    mapping_dict = {
        0: condition_label_mapping[0],
        1: condition_label_mapping[1],
        2: condition_label_mapping[2],
        3: condition_label_mapping[3],
        4: condition_label_mapping[4]
    }
    condition_list = [mapping_dict[i][x] for i, x in enumerate(idx)]
    return condition_list


def get_accuracy_for_one(
        one_pred,
        one_ground_truth,
        topk_get=[1, 3, 5, 10, 15],
        condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2']):

    condition_item2cols = {'c1': 0, 's1': 1, 's2': 2, 'r1': 3, 'r2': 4}
    calculate_cols = [condition_item2cols[x] for x in condition_to_calculate]

    repeat_number = one_pred.size(0)
    hit_mat = one_ground_truth.unsqueeze(0).repeat(repeat_number, 1) == one_pred
    hit_mat = hit_mat[:, calculate_cols]
    overall_hit_mat = hit_mat.sum(1) == hit_mat.size(1)

    topk_hit_df = pd.DataFrame()
    for k in topk_get:
        hit_mat_k = hit_mat[:k, :]
        overall_hit_mat_k = overall_hit_mat[:k]
        topk_hit = []
        for col_idx in range(hit_mat.size(1)):
            if hit_mat_k[:, col_idx].sum() != 0:
                topk_hit.append(1)
            else:
                topk_hit.append(0)
        if overall_hit_mat_k.sum() != 0:
            topk_hit.append(1)
        else:
            topk_hit.append(0)
        topk_hit_df[k] = topk_hit

    return topk_hit_df


def calculate_batch_topk_hit(
        device,
        batch_preds,
        batch_ground_truth,
        topk_get=[1, 3, 5, 10, 15],
        condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2']):

    batch_preds = torch.tensor(batch_preds).to(device)
    batch_ground_truth = batch_ground_truth

    one_batch_topk_acc_mat = np.zeros((len(condition_to_calculate) + 1, 5))
    for idx in range(batch_preds.size(0)):
        topk_hit_df = get_accuracy_for_one(
            batch_preds[idx],
            batch_ground_truth[idx],
            topk_get=topk_get,
            condition_to_calculate=condition_to_calculate)
        one_batch_topk_acc_mat += topk_hit_df.values
    return one_batch_topk_acc_mat


def test(model, test_dataloader, output_dir, beam, device, n_best=15,
         calculate_topk_accuracy=False,
         topk_results_fname='topk_accuracy.csv',
         condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2'],
         topk_get=[1, 3, 5, 10, 15],
         pretrain_embed=None):

    model.eval()
    model.decoder.not_softmax_out = False
    pred_conditions = []
    topk_acc_df = None

    if calculate_topk_accuracy:
        topk_acc_mat = torch.zeros(len(condition_to_calculate) + 1, 5)

    for batch in tqdm(test_dataloader, desc="Running Beam Search"):
        with torch.no_grad():
            batch_ib_graphs = batch["ib_graphs"]
            batch_mol_graphs = batch["mol_graphs"]
            batch_pfp = batch["pfp"]
            batch_rfp = batch["rfp"]
            batch_user_ids = batch["user_ids"]
            batch_labels = batch["labels"]

            if batch_ib_graphs is not None:
                batch_ib_graphs = batch_ib_graphs.to(device)
                node_features = batch_ib_graphs.ndata["features"].to(device)
            else:
                node_features = None

            if batch_mol_graphs is not None:
                batch_mol_graphs = batch_mol_graphs.to(device)

            if batch_pfp is not None:
                batch_pfp = batch_pfp.to(device)

            if batch_rfp is not None:
                batch_rfp = batch_rfp.to(device)

            if batch_labels is not None:
                batch_labels = batch_labels.long().to(device)

            if batch_user_ids is not None:
                batch_user_ids = batch_user_ids.to(device)

            if pretrain_embed is not None:
                text_emb = pretrain_embed.to(device)

            node_types = None
            edge_types = None
            max_len = batch_labels.shape[1] - 1

            tgt_tokens, scores = model.translate(
                batch_ib_graphs,
                node_features,
                node_types,
                edge_types,
                max_len,
                beam=None,
                pfp=batch_pfp,
                rfp=batch_rfp,
                product_graph=batch_mol_graphs,
                user_ids=batch_user_ids,
                text_emb=text_emb,
            )

            scores = torch.log(scores)

            tgt_tokens_list = [tgt_tokens[i].tolist() for i in range(tgt_tokens.size(0))]
            scores_list = [scores[i].tolist() for i in range(scores.size(0))]

            if calculate_topk_accuracy:
                one_batch_topk_acc_mat = calculate_batch_topk_hit(
                    device,
                    tgt_tokens_list,
                    batch_labels,
                    condition_to_calculate=condition_to_calculate
                )
                topk_acc_mat += one_batch_topk_acc_mat

            batch_results = []
            for one_group_tgt_tokens, one_group_scores in zip(tgt_tokens_list, scores_list):
                one_group_sentence = [
                    (idx2condition(tgt_tokens, model.condition_label_mapping), score)
                    for tgt_tokens, score in zip(one_group_tgt_tokens, one_group_scores)
                ]
                batch_results.append(one_group_sentence[:n_best])

            pred_conditions += batch_results

    if calculate_topk_accuracy:
        topk_acc_mat /= len(test_dataloader.dataset)
        topk_acc_df = pd.DataFrame(
            topk_acc_mat.numpy(),
            columns=[f'top-{k} accuracy' for k in topk_get]
        )
        topk_acc_df.index = condition_to_calculate + ['overall']
        os.makedirs(output_dir, exist_ok=True)
        topk_acc_df.to_csv(os.path.join(output_dir, topk_results_fname))

    return pred_conditions, topk_acc_df


def train_pretrain(model, loader, optimizer, device, epochs):
    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        progress_bar = tqdm(
            loader,
            desc=f"Pretrain {ep}/{epochs}",
            leave=False
        )
        for batch_idx, batch in enumerate(progress_bar):
            (batch_graphs, batch_mol_graphs), (batch_pfp, batch_rxnfp), _ = batch
            batch_graphs = batch_graphs.to(device)
            batch_mol_graphs = batch_mol_graphs.to(device)
            batch_rxnfp = batch_rxnfp.to(device)

            optimizer.zero_grad()
            loss = model.pretrain_forward(batch_graphs, batch_rxnfp, product_graphs=batch_mol_graphs)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)

            progress_bar.set_postfix({
                "Batch Loss": f"{loss.item():.4f}",
                "Avg Loss": f"{avg_loss:.4f}"
            })


def get_gamma(epoch, total_epochs, gamma_start=0.5, gamma_end=2.0):
    return gamma_start + (gamma_end - gamma_start) * (epoch / total_epochs)


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def weight_reset(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Sequential):
        for layer in m.children():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()


def load_partial_state_dict(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_state_dict = model.state_dict()
    filtered_ckpt = {}

    for k, v in ckpt.items():
        if k in model_state_dict:
            if model_state_dict[k].shape == v.shape:
                filtered_ckpt[k] = v
            else:
                logging.info(f"[WARN] Shape mismatch for '{k}': checkpoint {v.shape} vs model {model_state_dict[k].shape}. Skipping.")
        else:
            logging.info(f"[INFO] Key '{k}' not in model. Skipping.")

    missing, unexpected = model.load_state_dict(filtered_ckpt, strict=False)
    logging.info(f"[INFO] Loaded checkpoint with {len(filtered_ckpt)} parameters.")
    logging.info(f"[INFO] Missing keys: {missing}")
    logging.info(f"[INFO] Unexpected keys: {unexpected}")


def load_checkpoint(model, optimizer=None, scheduler=None, path="checkpoint.pt", device="cuda", strict=True):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    best_val_score = checkpoint['best_val_acc']
    return model, optimizer, scheduler, epoch, best_val_score


if __name__ == "__main__":
    set_random_seed(42)

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_path", type=str, default="train_reaction_data.parquet")
    parser.add_argument("--val_data_path", type=str, default="eval_reaction_data.parquet")
    parser.add_argument("--test_data_path", type=str, default="test_reaction_data.parquet")
    parser.add_argument("--dataset_root", type=str, default="dataset/USPTO_condition_final")
    parser.add_argument("--database_fname", type=str, default="USPTO_condition.csv")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1.0e-03)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beta1", help="Adam beta 1", type=float, default=0.9)
    parser.add_argument("--beta2", help="Adam beta 2", type=float, default=0.998)
    parser.add_argument("--weight_decay", type=float, default=5*10**-5, help="Adam weight decay. Default is 5*10^-5.")
    parser.add_argument("--in_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--out_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_relations", type=int, default=10)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--tgt_vocab_size", type=int, default=None)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument('--num_pers', type=int, default=2, help='The layer num for graph learner')
    parser.add_argument('--input_size', type=int, default=300, help='The input feature size of graph learner')
    parser.add_argument('--hidden_size', type=int, default=32, help='The hidden size of graph learner')
    parser.add_argument('--metric_type', type=str, default='attention', help='The metric function of graph learner')
    parser.add_argument('--top_k', type=int, default=10, help='The sim function of graph learner')
    parser.add_argument("--graph_type", type=str, default="prob", help="epsilonNN, KNN, prob")
    parser.add_argument("--feature_denoise", type=bool, default=False, help="")
    parser.add_argument("--kge", type=bool, default=False, help="use kge embedding")
    parser.add_argument('--khop', type=int, default=1, help='k-hop subgraph of target pair')
    parser.add_argument('--loss_weight', type=float, default=0.5, help='lambda')
    parser.add_argument('--embed_dim', type=int, default=256, help='The input feature size of graph learner')

    args = parser.parse_args()

    logging_config(folder='log/', name=datetime.now().strftime("%D:%H:%M:%S").replace('/', ':'), no_console=False)
    logging.info(args)

    database_df, condition_label_mapping = load_dataset(args.dataset_root, args.database_fname)
    args.tgt_vocab_size = len(condition_label_mapping[0])

    user_mode = 'assignee'

    user_embedding_matrix, num_users, _, train_loader = get_data_loader(
        database_df, batch_size=args.batch_size, ib_graph=True, mode='train', device=args.device, user_mode=user_mode
    )
    _, _, eval_dataset, eval_loader = get_data_loader(
        database_df, batch_size=args.batch_size, ib_graph=True, mode='val', device=args.device, user_mode=user_mode
    )
    _, _, test_dataset, test_loader = get_data_loader(
        database_df, batch_size=args.batch_size, ib_graph=True, mode='test', device=args.device, user_mode=user_mode
    )
    
    pretrain_loader = train_loader
    args.num_node_types = len(test_dataset.n_map)
    args.num_relations = len(test_dataset.rel_map)

    pretrained_user_emb = True
    if pretrained_user_emb:
        user_embedding_tensor = torch.from_numpy(user_embedding_matrix)
    else:
        user_embedding_tensor = None

    model = ReactionConditionPredictor(
        args=args,
        in_dim=args.in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_relations=args.num_relations,
        num_node_types=args.num_node_types,
        d_model=args.d_model,
        num_decoder_layers=args.num_decoder_layers,
        tgt_vocab_size=args.tgt_vocab_size,
        dim_feedforward=args.dim_feedforward,
        condition_label_mapping=condition_label_mapping,
        dropout=args.dropout,
        num_users=num_users,
        pretrained_user_emb=user_embedding_tensor
    ).to(args.device)

    reg = Regularization(model, args.weight_decay)

    ft_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(ft_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.7,
        patience=2,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience = 10
    counter = 0
    start_epoch = 0

    saved_models = deque(maxlen=2)

    for epoch in range(start_epoch + 1, args.epochs):
        reg = None
        train_loss, train_loss_detail = train(
            model, train_loader, optimizer, args.device, scheduler=scheduler, reg=reg, pretrain_embed=user_embedding_tensor
        )

        logging.info(
            f"Epoch {epoch + 1}/{args.epochs}, Train Loss: {train_loss:.4f}, "
            f"C1: {train_loss_detail['loss_catalyst1']:.3f}, "
            f"S1: {train_loss_detail['loss_solvent1']:.3f}, "
            f"S2: {train_loss_detail['loss_solvent2']:.3f}, "
            f"R1: {train_loss_detail['loss_reagent1']:.3f}, "
            f"R2: {train_loss_detail['loss_reagent2']:.3f}"
        )

        val_loss, val_acc = validate(model, eval_loader, args.device, reg=reg, pretrain_embed=user_embedding_tensor)
        logging.info(f"Epoch {epoch + 1}/{args.epochs}, Val Loss: {val_loss:.4f}, Val Top-1 Acc: {val_acc:.4f}")

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            counter = 0
            best_val_acc = val_acc

            path_name = f"PrefNet_best_mode_{user_mode}_pretrainedversion_multiInterest_Text-deepseekv32.text-embedding-3-small_embeddings_{epoch}.pth"
            if debug:
                path_name = "Test_" + path_name

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
            }, path_name)

            logging.info(f"Best model saved as {path_name} (Acc={val_acc:.4f})")

            if len(saved_models) == saved_models.maxlen:
                old_path = saved_models.popleft()
                if os.path.exists(old_path):
                    os.remove(old_path)
                    logging.info(f"🗑️  Deleted old model: {old_path}")

            saved_models.append(path_name)
        else:
            counter += 1
            logging.info(f"No improvement. Early stop counter = {counter}/{patience}")
            if counter >= patience:
                logging.info(f"Stopping early at epoch {epoch + 1}")
                break

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc,
    }, "final_" + path_name)

    logging.info("Final model saved as final_model.pth")

    pred_conditions, topk_acc_df = test(
        model=model,
        test_dataloader=test_loader,
        output_dir="output/",
        beam=None,
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_best=15,
        calculate_topk_accuracy=True,
        topk_results_fname="topk_accuracy.csv",
        condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2'],
        pretrain_embed=user_embedding_tensor
    )
    logging.info(topk_acc_df)
