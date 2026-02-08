import torch
import argparse
import pandas as pd
from torch.utils.data import DataLoader
from dataset import get_data_loader, load_dataset
from model.model_pref_multiInterest import ReactionConditionPredictor
from tqdm import tqdm
import os
import numpy as np


def load_model(model_path, args, condition_label_mapping, device, num_users, pretrained_user_emb=None):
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
        pretrained_user_emb=pretrained_user_emb
    ).to(args.device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()
    print(model)
    print(f"Model loaded from {model_path}")
    return model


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
    one_batch_topk_acc_mat = np.zeros((len(condition_to_calculate) + 1, 5))

    for idx in range(batch_preds.size(0)):
        topk_hit_df = get_accuracy_for_one(
            batch_preds[idx],
            batch_ground_truth[idx],
            topk_get=topk_get,
            condition_to_calculate=condition_to_calculate)
        one_batch_topk_acc_mat += topk_hit_df.values

    return one_batch_topk_acc_mat


def predict(model, test_dataloader, device, output_dir, beam, n_best=15,
            calculate_topk_accuracy=False,
            topk_results_fname='topk_accuracy.csv',
            condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2'],
            topk_get=[1, 3, 5, 10, 15],
            pretrain_embed=None):

    model.eval()
    model.decoder.not_softmax_out = False

    pred_conditions = []
    true_labels_all = []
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

            for true_label in batch_labels.tolist():
                true_labels_all.append(idx2condition(true_label, model.condition_label_mapping))

            node_types = None
            edge_types = None
            max_len = batch_labels.shape[1] - 1

            tgt_tokens, scores = model.translate(
                batch_ib_graphs,
                node_features,
                node_types,
                edge_types,
                max_len,
                beam,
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
        topk_acc_df.to_csv(
            os.path.join(output_dir, topk_results_fname),
            float_format='%.4f',
            sep='\t'
        )

    rows = []
    for i, (true_names, preds) in enumerate(zip(true_labels_all, pred_conditions)):
        top1_names, top1_score = preds[0]
        for t_i, task in enumerate(condition_to_calculate):
            rows.append({
                'sample_id': i,
                'task': task,
                'true_label': true_names[t_i],
                'pred_label': top1_names[t_i],
                'pred_score': float(top1_score),
                'correct': (true_names[t_i] == top1_names[t_i])
            })

    error_df = pd.DataFrame(rows)
    error_path = os.path.join(output_dir, 'pref_error_analysis.csv')
    error_df.to_csv(error_path, index=False)
    print(f"Error analysis saved to {error_path}")

    return pred_conditions, topk_acc_df, error_df


def main(args):
    device = args.device
    test_dataset, condition_label_mapping = load_dataset(
        args.dataset_root,
        args.database_fname
    )

    args.tgt_vocab_size = len(condition_label_mapping[0])

    user_embedding_matrix, num_users, test_dataset, test_loader = get_data_loader(
        test_dataset,
        batch_size=args.batch_size,
        ib_graph=True,
        mode="test",
        device=device,
        user_mode='assignee'
    )

    args.num_node_types = len(test_dataset.n_map)
    args.num_relations = len(test_dataset.rel_map)

    user_embedding_tensor = torch.from_numpy(user_embedding_matrix)

    model = load_model(
        args.model_path,
        args,
        condition_label_mapping,
        device,
        num_users,
        pretrained_user_emb=user_embedding_tensor
    )

    pred_conditions, topk_acc_df, error_df = predict(
        model=model,
        test_dataloader=test_loader,
        output_dir="output/",
        beam=None,
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_best=15,
        calculate_topk_accuracy=True,
        topk_results_fname="PrefNet_MultiInterest_topk_accuracy_v5.csv",
        condition_to_calculate=['c1', 's1', 's2', 'r1', 'r2'],
        pretrain_embed=user_embedding_tensor
    )

    output_file = os.path.join(args.output_dir, "PrefNet_MultiInterest_inference_results.csv")
    pd.DataFrame(pred_conditions).to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    print(topk_acc_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str,
                        default="xxx.pth")
    parser.add_argument("--test_data_path", type=str, default="test_reaction_data.parquet")
    parser.add_argument("--dataset_root", type=str, default="dataset/USPTO_condition_final")
    parser.add_argument("--database_fname", type=str, default="USPTO_condition.csv")
    parser.add_argument("--output_dir", type=str, default="output")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--in_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--out_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_relations", type=int, default=11)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--tgt_vocab_size", type=int, default=None)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument('--num_pers', type=int, default=2)
    parser.add_argument('--input_size', type=int, default=300)
    parser.add_argument('--hidden_size', type=int, default=32)
    parser.add_argument('--metric_type', type=str, default='attention')
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument("--graph_type", type=str, default="prob")
    parser.add_argument("--feature_denoise", type=bool, default=False)
    parser.add_argument("--kge", type=bool, default=False)
    parser.add_argument('--khop', type=int, default=1)
    parser.add_argument('--loss_weight', type=float, default=0.5)
    parser.add_argument('--embed_dim', type=int, default=256)

    args = parser.parse_args()
    main(args)