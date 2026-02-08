import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import dgl

from dgl.nn.pytorch import NNConv
from dgl.nn import Set2Set
from torch_scatter import scatter_add
import logging


VERY_SMALL_NUMBER = 1e-12
INF = 1e20


class MPNN(nn.Module):

    def __init__(self, node_in_feats, edge_in_feats, hidden_feats=64,
                 num_step_message_passing=3, num_step_set2set=3, num_layer_set2set=1,
                 readout_feats=1024):
        super().__init__()

        self.project_node_feats = nn.Sequential(
            nn.Linear(node_in_feats, hidden_feats), nn.ReLU()
        )

        self.num_step_message_passing = num_step_message_passing

        edge_network = nn.Linear(edge_in_feats, hidden_feats * hidden_feats)

        self.gnn_layer = NNConv(
            in_feats=hidden_feats,
            out_feats=hidden_feats,
            edge_func=edge_network,
            aggregator_type='sum'
        )

        self.activation = nn.ReLU()
        self.gru = nn.GRU(hidden_feats, hidden_feats)

        self.readout = Set2Set(
            input_dim=hidden_feats * 2,
            n_iters=num_step_set2set,
            n_layers=num_layer_set2set
        )

        self.sparsify = nn.Sequential(
            nn.Linear(hidden_feats * 4, readout_feats),
            nn.PReLU()
        )

    def forward(self, g):
        node_feats = g.ndata['features']
        edge_feats = g.edata['features']

        node_feats = self.project_node_feats(node_feats)
        hidden_feats = node_feats.unsqueeze(0)

        node_aggr = [node_feats]
        for _ in range(self.num_step_message_passing):
            node_feats = self.activation(
                self.gnn_layer(g, node_feats, edge_feats)
            ).unsqueeze(0)
            node_feats, hidden_feats = self.gru(node_feats, hidden_feats)
            node_feats = node_feats.squeeze(0)

        node_aggr.append(node_feats)
        node_aggr = torch.cat(node_aggr, 1)

        readout = self.readout(g, node_aggr)
        graph_feats = self.sparsify(readout)

        return node_feats, graph_feats


class ResidualEasyMLPReactionConditionDecoder(nn.Module):

    def __init__(self, input_dim, user_dim, output_dims, dropout_rate=0.2):
        super().__init__()

        self.output_dims = output_dims
        self.dropout_rate = dropout_rate
        self.not_softmax_out = self.training

        self.h_dim = 4096
        out_size = 256
        hidden_size = 512

        fp_input_dim = input_dim * 2 + user_dim

        self.project_r = nn.Sequential(
            nn.Linear(fp_input_dim, 4096),
            nn.PReLU()
        )

        self.embed_c1 = nn.Linear(output_dims['catalyst1'], out_size)
        self.embed_s1 = nn.Linear(output_dims['solvent1'], out_size)
        self.embed_s2 = nn.Linear(output_dims['solvent2'], out_size)
        self.embed_r1 = nn.Linear(output_dims['reagent1'], out_size)

        self.c1_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['catalyst1'])
        )

        self.s1_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent1'])
        )

        self.s2_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent2'])
        )

        self.r1_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent1'])
        )

        self.r2_func = nn.Sequential(
            nn.Linear(self.h_dim + out_size * 4, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent2'])
        )

        self.s1_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent1'])
        )

        self.s2_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['solvent2'])
        )

        self.r1_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent1'])
        )

        self.r2_aux_func = nn.Sequential(
            nn.Linear(self.h_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_dims['reagent2'])
        )

    def fp_func(self, fp_input):
        x = self.project_r(fp_input)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return x

    def get_one_hot_input(self, label, dim):
        return F.one_hot(label.long(), num_classes=dim).float()

    def forward(self, fp_input, c1=None, s1=None, s2=None, r1=None, r2=None):

        x = self.fp_func(fp_input)

        c1_logits = self.c1_func(x)
        c1_embed = F.relu(self.embed_c1(
            self.get_one_hot_input(c1, self.output_dims['catalyst1'])
        ))

        s1_logits = None
        s1_embed = None
        if s1 is not None:
            s1_embed = F.relu(self.embed_s1(
                self.get_one_hot_input(s1, self.output_dims['solvent1'])
            ))
            s1_logits = self.s1_func(torch.cat([x, c1_embed], dim=1)) + self.s1_aux_func(x)

        s2_logits = None
        s2_embed = None
        if s2 is not None and s1_embed is not None:
            s2_embed = F.relu(self.embed_s2(
                self.get_one_hot_input(s2, self.output_dims['solvent2'])
            ))
            s2_logits = self.s2_func(
                torch.cat([x, c1_embed, s1_embed], dim=1)
            ) + self.s2_aux_func(x)

        r1_logits = None
        r1_embed = None
        if r1 is not None and s2_embed is not None:
            r1_embed = F.relu(self.embed_r1(
                self.get_one_hot_input(r1, self.output_dims['reagent1'])
            ))
            r1_logits = self.r1_func(
                torch.cat([x, c1_embed, s1_embed, s2_embed], dim=1)
            ) + self.r1_aux_func(x)

        r2_logits = None
        if r2 is not None and r1_embed is not None:
            r2_logits = self.r2_func(
                torch.cat([x, c1_embed, s1_embed, s2_embed, r1_embed], dim=1)
            ) + self.r2_aux_func(x)

        if not self.not_softmax_out:
            c1_logits = F.softmax(c1_logits, dim=1)
            s1_logits = F.softmax(s1_logits, dim=1)
            s2_logits = F.softmax(s2_logits, dim=1)
            r1_logits = F.softmax(r1_logits, dim=1)
            r2_logits = F.softmax(r2_logits, dim=1)

        return c1_logits, s1_logits, s2_logits, r1_logits, r2_logits


class PseudoMultiInterestEncoder(nn.Module):

    def __init__(self, in_dim, out_dim, K=4, dropout=0.1):
        super().__init__()
        self.K = K
        self.out_dim = out_dim
        self.proj = nn.Linear(in_dim, K * out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_emb):
        B = text_emb.size(0)
        x = self.proj(text_emb)
        x = x.view(B, self.K, self.out_dim)
        x = self.norm(x)
        x = self.dropout(x)
        return x


class ReactionAwareAggregator(nn.Module):

    def __init__(self, interest_dim, query_dim, dropout=0.1, mode='full'):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, interest_dim)
        self.norm = nn.LayerNorm(interest_dim)
        self.dropout = nn.Dropout(dropout)
        self.mode = mode

    def forward(self, interests, query):

        if self.mode == "mean":
            fused = self.norm(interests.mean(dim=1))
            return fused, None

        q = self.norm(self.query_proj(query))
        scores = torch.sum(interests * q.unsqueeze(1), dim=-1) / math.sqrt(interests.size(-1))
        weights = self.dropout(torch.softmax(scores, dim=1))
        fused = self.norm(torch.sum(interests * weights.unsqueeze(-1), dim=1))
        return fused, weights


class ReactionConditionPredictor(nn.Module):

    def __init__(self, args, in_dim, hidden_dim, out_dim, num_heads, num_layers,
                 num_relations, d_model, num_decoder_layers, tgt_vocab_size,
                 dim_feedforward, condition_label_mapping, num_node_types,
                 dropout=0.1, num_users=50000, pretrained_user_emb=None,
                 user_emb_trainable=True, user_init_method="xavier"):

        super().__init__()

        self.user_dim = 128
        self.K = 4

        if pretrained_user_emb is not None:
            ada_dim = pretrained_user_emb.size(1)
            self.embedding = nn.Embedding.from_pretrained(
                torch.tensor(pretrained_user_emb, dtype=torch.float32),
                freeze=not user_emb_trainable
            )
        else:
            ada_dim = 1536
            self.embedding = nn.Embedding(num_users, ada_dim)

        self.text_interest_encoder = PseudoMultiInterestEncoder(
            in_dim=ada_dim,
            out_dim=self.user_dim,
            K=self.K
        )

        self.text_interest_agg = ReactionAwareAggregator(
            interest_dim=self.user_dim,
            query_dim=256
        )

        self.mpn = MPNN(
            node_in_feats=105,
            edge_in_feats=10,
            hidden_feats=300,
            num_step_message_passing=2
        )

        self.condition_label_mapping = condition_label_mapping
        self.condition2label = {
            "catalyst1": len(condition_label_mapping[0]),
            "solvent1": len(condition_label_mapping[1]),
            "solvent2": len(condition_label_mapping[2]),
            "reagent1": len(condition_label_mapping[3]),
            "reagent2": len(condition_label_mapping[4]),
        }

        self.decoder = ResidualEasyMLPReactionConditionDecoder(
            input_dim=d_model,
            user_dim=self.user_dim,
            output_dims=self.condition2label
        )

        self.old_g_projector = nn.Linear(300, 256)
        self.loss_fn = nn.CrossEntropyLoss()

    def get_node_to_graph_map(self, batched_graph):
        num_nodes_per_graph = batched_graph.batch_num_nodes()
        return torch.cat([
            torch.full((n,), i, dtype=torch.long)
            for i, n in enumerate(num_nodes_per_graph)
        ], dim=0)

    def extract_reactant_product_features(self, node_feat, batch, role):
        reactant = scatter_add(node_feat[role == 0], batch[role == 0], dim=0)
        product = scatter_add(node_feat[role == 1], batch[role == 1], dim=0)
        return reactant, product

    def forward(self, g, node_features, tgt, product_graph=None, user_ids=None):

        node_feat, _ = self.mpn(product_graph)

        node_batch = self.get_node_to_graph_map(g).to(node_feat.device)
        node_role = product_graph.ndata['role'].to(node_feat.device)

        r_repr, p_repr = self.extract_reactant_product_features(
            node_feat, node_batch, node_role
        )

        r_proj = self.old_g_projector(r_repr)
        p_proj = self.old_g_projector(p_repr)
        g_out = p_proj - r_proj

        text_embed = self.embedding(user_ids)
        interests = self.text_interest_encoder(text_embed)
        user_emb, _ = self.text_interest_agg(interests, g_out)

        fp_input = torch.cat([g_out, p_proj, user_emb], dim=1)

        c1, s1, s2, r1, r2 = tgt[:, 0], tgt[:, 1], tgt[:, 2], tgt[:, 3], tgt[:, 4]

        outputs = self.decoder(fp_input, c1, s1, s2, r1, r2)

        logits = dict(zip(
            ['catalyst1', 'solvent1', 'solvent2', 'reagent1', 'reagent2'],
            outputs
        ))

        return logits, 0.0
    
    def translate(self, g, node_features, node_types, edge_types, max_len, beam=None, pfp=None, rfp=None, product_graph=None, user_ids=None,text_emb=None):
        
        if beam is None:
            beam = {'c1': 1, 's1': 3, 's2': 1, 'r1': 5, 'r2': 1}
            
        
        new_node_feature, new_graph_feature = self.mpn(product_graph)
        
        node_batch = self.get_node_to_graph_map(g)
        
        node_role = product_graph.ndata['role']
        device = new_node_feature.device  

        node_batch = node_batch.to(device)
        node_role = node_role.to(device) 
        reactant_repr, product_repr = self.extract_reactant_product_features(
            new_node_feature,
            batch=node_batch,     
            role=node_role        
        )
        
        
        reactant_proj = self.old_g_projector(reactant_repr)
        product_proj = self.old_g_projector(product_repr)
        
        g_out = product_proj - reactant_proj
        
        target_embed = self.embedding(user_ids)
        text_interests = self.text_interest_encoder(target_embed)
        user_emb, interest_weights = self.text_interest_agg(text_interests, query=g_out)
             
        fp_input = torch.cat([g_out, product_proj, user_emb], dim=1)
        
        one_batch_preds = []
        one_batch_scores = []
        
        fp_embed = self.decoder.fp_func(fp_input)
        
        c1_preds = self.decoder.c1_func(fp_embed)
        
        c1_preds = F.softmax(c1_preds, dim=1)
        
        c1_scores, c1_cdts = c1_preds.squeeze().topk(beam['c1'])
        
        for c1_top in range(c1_cdts.size(-1)):
            
            c1_pred = c1_cdts[:, c1_top]
            c1_score = c1_scores[:, c1_top]

            c1_input = self.decoder.get_one_hot_input(
                c1_pred, self.condition2label['catalyst1'])
            
            c1_input = F.relu(self.decoder.embed_c1(c1_input))
            
            s1_preds = self.decoder.s1_func(torch.cat([fp_embed, c1_input], dim=1))
            s1_preds += self.decoder.s1_aux_func(fp_embed)
            
            s1_preds = F.softmax(s1_preds, dim=1)
                
            s1_scores, s1_cdts = s1_preds.squeeze().topk(beam['s1'])
            for s1_top in range(s1_cdts.size(-1)):
                s1_pred = s1_cdts[:, s1_top]
                s1_score = s1_scores[:, s1_top]
                s1_input = self.decoder.get_one_hot_input(
                    s1_pred, self.condition2label['solvent1'])
                
                s1_input = F.relu(self.decoder.embed_s1(s1_input))
                s2_preds = self.decoder.s2_func(torch.cat([fp_embed, c1_input, s1_input], dim=1))
                s2_preds += self.decoder.s2_aux_func(fp_embed)
                
                s2_preds = F.softmax(s2_preds, dim=1)
                
                s2_scores, s2_cdts = s2_preds.squeeze().topk(
                    beam['s2'])
                for s2_top in range(s2_cdts.size(-1)):
                    s2_pred = s2_cdts[:, s2_top]
                    s2_score = s2_scores[:, s2_top]
                    s2_input = self.decoder.get_one_hot_input(
                        s2_pred, self.condition2label['solvent2'])

                    s2_input = F.relu(self.decoder.embed_s2(s2_input))
                    r1_preds = self.decoder.r1_func(torch.cat([fp_embed, c1_input, s1_input, s2_input], dim=1))
                    r1_preds += self.decoder.r1_aux_func(fp_embed)
                    
                    r1_preds = F.softmax(r1_preds, dim=1)
                
                    r1_scores, r1_cdts = r1_preds.squeeze().topk(
                        beam['r1'])
                    for r1_top in range(r1_cdts.size(-1)):
                        
                        r1_pred = r1_cdts[:, r1_top]
                        r1_score = r1_scores[:, r1_top]
                        r1_input = self.decoder.get_one_hot_input(
                            r1_pred, self.condition2label['reagent1'])

                        r1_input = F.relu(self.decoder.embed_r1(r1_input))
                        r2_preds = self.decoder.r2_func(torch.cat([fp_embed, c1_input, s1_input, s2_input, r1_input], dim=1))
                        r2_preds += self.decoder.r2_aux_func(fp_embed)
                        r2_preds = F.softmax(r2_preds, dim=1)
                        
                        r2_scores, r2_cdts = r2_preds.squeeze().topk(
                            beam['r2'])
                        for r2_top in range(r2_cdts.size(-1)):
                            
                            r2_pred = r2_cdts[:, r2_top]
                            r2_score = r2_scores[:, r2_top]
                            
                            one_pred = torch.cat([c1_pred.unsqueeze(1), s1_pred.unsqueeze(
                                1), s2_pred.unsqueeze(1), r1_pred.unsqueeze(1), r2_pred.unsqueeze(1)], dim=-1)
                            one_score = c1_score * s1_score * s2_score * r1_score * r2_score
                            one_batch_preds.append(one_pred)
                            one_batch_scores.append(one_score)

        one_batch_preds = torch.stack(one_batch_preds, dim=0)  # (beam_size, batch_size, tgt_length=5)
        one_batch_scores = torch.stack(one_batch_scores, dim=0)  # (beam_size, batch_size)
        
        sorted_one_batch_preds = []
        sorted_one_batch_scores = []
        batch_size = g_out.size(0)  # 16

        for n in range(batch_size):
            sorted_indices = one_batch_scores[:, n].argsort(descending=True) 
            sorted_one_batch_preds.append(one_batch_preds[sorted_indices, n, :]) 
            sorted_one_batch_scores.append(one_batch_scores[sorted_indices, n]) 

       
        sorted_one_batch_preds = torch.cat(
                [x.unsqueeze(0) for x in sorted_one_batch_preds], dim=0)
        sorted_one_batch_scores = torch.cat(
                [x.unsqueeze(0) for x in sorted_one_batch_scores], dim=0)

       
        return sorted_one_batch_preds, sorted_one_batch_scores
