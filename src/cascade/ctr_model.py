import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
N_TAGS=11740
MAX_LEN=50

class CrossNetwork(nn.Module):
    def __init__(self, input_dim, rank, n_layers):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for _ in range(n_layers):
            self.down.append(nn.Linear(input_dim, rank, bias=False))
            self.up.append(nn.Linear(rank, input_dim, bias=True))

    def forward(self, x0):
        x = x0
        for down, up in zip(self.down, self.up):
            x = x0 * up(down(x)) + x
        return x


class AUGRU(nn.Module):
    """GRU dont la porte d'écriture est modulée par l'attention."""
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.input_gates = nn.Linear(hidden, 3 * hidden)
        self.state_gates = nn.Linear(hidden, 3 * hidden)

    def forward(self, interests, attention, mask):
        # Pré-calcul des projections d'entrée pour éviter 50 appels Linear.
        gates = self.input_gates(interests)
        state = gates.new_zeros((gates.shape[0], self.hidden))
        for t in range(gates.shape[1]):
            ir, iz, ih = gates[:, t].chunk(3, dim=-1)
            hr, hz, hh = self.state_gates(state).chunk(3, dim=-1)
            reset = torch.sigmoid(ir + hr)
            update = torch.sigmoid(iz + hz)
            candidate = torch.tanh(ih + reset * hh)
            write = update * attention[:, t:t+1].to(update.dtype)
            new_state = (1 - write) * state + write * candidate
            state = torch.where(mask[:, t:t+1], new_state, state)
        return state


class DIENModel(nn.Module):
    def __init__(self, embeddings, tags, cfg):
        super().__init__()
        d = cfg['d_model']
        h = cfg['dien_hidden']
        self.hidden = h
        self.multimodal = nn.Embedding.from_pretrained(torch.from_numpy(embeddings.copy()), freeze=True, padding_idx=0)
        self.register_buffer('tags_by_item', torch.from_numpy(tags.copy()))
        self.id_embedding = nn.Embedding(len(embeddings), cfg['item_id_dim'], padding_idx=0)
        self.tag_embedding = nn.Embedding(N_TAGS, cfg['tag_dim'], padding_idx=0)
        self.mm_projection = nn.Linear(128, cfg['multimodal_projection_dim'], bias=False)
        self.item_norm = nn.LayerNorm(d)
        self.extractor = nn.GRU(d, h, batch_first=True)
        self.query = nn.Linear(d, h, bias=False)
        self.key = nn.Linear(h, h, bias=False)
        self.evolution = AUGRU(h)
        self.interest_projection = nn.Linear(h, d, bias=False)
        self.pool_projection = nn.Linear(h, d, bias=False)
        # Projection pour la prédiction du prochain item dans l'historique.
        self.aux_projection = nn.Linear(h, d, bias=False)
        self.likes_embedding = nn.Embedding(11, cfg['side_dim'], padding_idx=0)
        self.views_embedding = nn.Embedding(11, cfg['side_dim'], padding_idx=0)
        input_dim = 4*d + 2*cfg['side_dim']
        self.input_norm = nn.LayerNorm(input_dim)
        self.cross = CrossNetwork(input_dim, cfg['cross_rank'], cfg['cross_layers'])
        deep = []
        previous = input_dim
        for width in cfg['deep_dims']:
            deep.extend([nn.Linear(previous, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(cfg['dropout'])])
            previous = width
        self.deep = nn.Sequential(*deep)
        self.output = nn.Linear(input_dim + previous, 1)
        for layer in [self.id_embedding, self.tag_embedding, self.likes_embedding, self.views_embedding]:
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                layer.weight[0].zero_()
        self.use_relations = bool(cfg['relation_aware'])
        if self.use_relations:
            self.alpha = nn.Parameter(torch.zeros(()))
            self.beta = nn.Parameter(torch.zeros(()))
            self.gamma = nn.Parameter(torch.zeros(()))
            self.register_buffer('unit_embeddings', F.normalize(self.multimodal.weight.detach(), dim=-1, eps=1e-12), persistent=False)
            unique = tags.copy()
            for j in range(1, unique.shape[1]):
                duplicate = (unique[:, j:j+1] == unique[:, :j]).any(axis=1)
                unique[duplicate, j] = 0
            self.register_buffer('unique_tags', torch.from_numpy(unique), persistent=False)

    def encode_items(self, ids):
        tag_ids = self.tags_by_item[ids]
        tag_mask = (tag_ids != 0).unsqueeze(-1)
        tag_mean = (self.tag_embedding(tag_ids) * tag_mask).sum(dim=-2) / tag_mask.sum(dim=-2).clamp(min=1)
        mm = self.mm_projection(self.multimodal(ids))
        x = self.item_norm(torch.cat([self.id_embedding(ids), tag_mean, mm], dim=-1))
        return x * (ids != 0).unsqueeze(-1)

    def relation_scores(self, hist, target):
        with torch.autocast(device_type=hist.device.type, enabled=False):
            cosine = (self.unit_embeddings[hist] * self.unit_embeddings[target].unsqueeze(1)).sum(-1).clamp(-1, 1)
            ht = self.unique_tags[hist]
            tt = self.unique_tags[target]
            common = ((tt[:, None, :, None] == ht[:, :, None, :]) & (tt[:, None, :, None] != 0)).any(-1).sum(-1).float()
            nt = (tt != 0).sum(-1, keepdim=True).float()
            nh = (ht != 0).sum(-1).float()
            jaccard = common / (nt + nh - common).clamp(min=1)
            coverage = common / nt.clamp(min=1)
            return self.alpha * cosine + self.beta * jaccard + self.gamma * coverage

    def forward(self, batch, negative_ids=None):
        # Conversion padding gauche -> padding droite, sans modifier l'ordre temporel.
        hist = batch['hist']
        lengths = (hist != 0).sum(1)
        width = max(1, int(lengths.max().item()))
        positions = torch.arange(width, device=hist.device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)
        indices = (hist.shape[1] - lengths.unsqueeze(1) + positions).clamp(max=hist.shape[1]-1)
        hist = hist.gather(1, indices).masked_fill(~mask, 0)
        items = self.encode_items(hist)
        target = self.encode_items(batch['item'])
        # GRU unidirectionnel : aucun accès au prochain item pour l'état h_t.
        interests, _ = self.extractor(items)
        interests = interests * mask.unsqueeze(-1)
        scores = (self.key(interests) * self.query(target).unsqueeze(1)).sum(-1) / self.hidden**0.5
        scores = scores.float()
        if self.use_relations:
            scores = scores + self.relation_scores(hist, batch['item'])
        # Softmax stable même pour un historique vide.
        attention = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1) * mask
        evolved = self.evolution(interests, attention, mask)
        attended = self.interest_projection(evolved)
        pooled = self.pool_projection(interests.sum(1) / lengths.unsqueeze(1).clamp(min=1))
        x = torch.cat([target, attended, pooled, target * attended,
                       self.likes_embedding(batch['likes']), self.views_embedding(batch['views'])], dim=1)
        x = self.input_norm(x)
        logits = self.output(torch.cat([self.cross(x), self.deep(x)], dim=1)).squeeze(1)
        if negative_ids is None:
            return logits
        # Un négatif synthétique par historique, réutilisé pour ses transitions.
        # Il est exclu s'il est présent dans cet historique (ou vaut zéro).
        valid_neg = (negative_ids != 0) & ~(hist == negative_ids.unsqueeze(1)).any(1)
        transitions = mask[:, :-1] & mask[:, 1:] & valid_neg.unsqueeze(1)
        query = self.aux_projection(interests[:, :-1]).float()
        pos = (query * items[:, 1:].float()).sum(-1) / items.shape[-1]**0.5
        neg = (query * self.encode_items(negative_ids).float().unsqueeze(1)).sum(-1) / items.shape[-1]**0.5
        # BCE stable sur les vrais prochains items et les négatifs synthétiques.
        terms = (F.softplus(-pos) + F.softplus(neg)) * 0.5
        count = transitions.sum()
        aux = (terms * transitions).sum() / count.clamp(min=1)
        return logits, aux, count


def CTRModel(embeddings, tags, cfg):
    assert cfg['architecture'] == 'dien' and not cfg['relation_aware']
    return DIENModel(embeddings, tags, cfg)

