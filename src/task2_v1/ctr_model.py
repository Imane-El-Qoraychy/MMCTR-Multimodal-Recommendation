import torch
from torch import nn
from torch.nn import functional as F

# ============================================================
# 17. SHARED ITEM ENCODER
# ============================================================

class ItemEncoder(nn.Module):
    def __init__(self,embeddings,tags,cfg):
        super().__init__()
        m = cfg['model']
        self.ids = nn.Embedding(cfg['catalog_size'],m['item_id_dim'],padding_idx=0)
        self.tags = nn.Embedding(cfg['tag_vocab'],m['tag_dim'],padding_idx=0)
        self.multimodal = nn.Embedding.from_pretrained(torch.as_tensor(embeddings).clone(),freeze=True,padding_idx=0)
        self.register_buffer('tag_ids',torch.as_tensor(tags,dtype=torch.long).clone())
        self.projection = nn.Linear(128,m['multimodal_projection_dim'])
        self.norm = nn.LayerNorm(m['d_model'])
    def forward(self,ids):
        tag_ids = self.tag_ids[ids]
        mask = tag_ids.ne(0).unsqueeze(-1)
        tag_vectors = self.tags(tag_ids)
        tag_mean = (tag_vectors*mask).sum(dim=-2)/mask.sum(dim=-2).clamp_min(1)
        values = torch.cat([self.ids(ids),tag_mean,self.projection(self.multimodal(ids))],dim=-1)
        return self.norm(values)*ids.ne(0).unsqueeze(-1)


# ============================================================
# 18. GRU INTEREST EXTRACTION
# ============================================================

class InterestExtraction(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        m = cfg['model']
        self.gru = nn.GRU(m['d_model'],m['dien_hidden'],batch_first=True)
    def forward(self,history,mask):
        states,_ = self.gru(history)
        return states*mask.unsqueeze(-1)


# ============================================================
# 19. TARGET AWARE ATTENTION
# ============================================================

class TargetAttention(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        m = cfg['model']
        self.target = nn.Linear(m['d_model'],m['dien_hidden'])
        self.state = nn.Linear(m['dien_hidden'],m['dien_hidden'])
        self.scale = m['dien_hidden']**0.5
    def forward(self,target,states,mask):
        scores = (self.target(target).unsqueeze(1)*self.state(states)).sum(-1).float()/self.scale
        scores = scores.masked_fill(~mask,-1e9)
        weights = torch.softmax(scores,dim=1)*mask
        return weights/weights.sum(1,keepdim=True).clamp_min(1e-12)


# ============================================================
# 20. CELLULE AUGRU
# ============================================================

class AUGRUCell(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.input_gates = nn.Linear(hidden,3*hidden)
        self.state_gates = nn.Linear(hidden,3*hidden)
    def forward(self,input_gates,state,attention):
        x_r,x_u,x_n = input_gates.chunk(3,dim=-1)
        h_r,h_u,h_n = self.state_gates(state).chunk(3,dim=-1)
        reset = torch.sigmoid(x_r+h_r)
        update = torch.sigmoid(x_u+h_u)
        candidate = torch.tanh(x_n+reset*h_n)
        weight = attention.unsqueeze(-1)*update
        return (1-weight)*state+weight*candidate


# ============================================================
# 21. INTEREST EVOLUTION
# ============================================================

class InterestEvolution(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        m = cfg['model']
        self.cell = AUGRUCell(m['dien_hidden'])
        self.final_projection = nn.Linear(m['dien_hidden'],m['d_model'])
        self.mean_projection = nn.Linear(m['dien_hidden'],m['d_model'])
    def forward(self,states,attention,mask):
        state = states.new_zeros(states.shape[0],states.shape[-1])
        gates = self.cell.input_gates(states)
        for step in range(states.shape[1]):
            updated = self.cell(gates[:,step],state,attention[:,step])
            state = torch.where(mask[:,step,None],updated,state)
        lengths = mask.sum(1,keepdim=True)
        mean = states.sum(1)/lengths.clamp_min(1)
        nonempty = lengths.gt(0)
        return self.final_projection(state)*nonempty,self.mean_projection(mean)*nonempty


# ============================================================
# 22. ECHANTILLONNAGE DES NEGATIFS
# ============================================================

def sample_negatives(history,pool):
    # Rejet exact : un seul negatif par historique, absent de celui-ci.
    indices = torch.randint(len(pool),(history.shape[0],),device=history.device)
    negative = pool[indices]
    invalid = (negative[:,None]==history).any(1)
    attempts = 0
    while invalid.any():
        count = int(invalid.sum().item())
        negative[invalid] = pool[torch.randint(len(pool),(count,),device=history.device)]
        invalid = (negative[:,None]==history).any(1)
        attempts += 1
        if attempts > 100:
            raise RuntimeError('Echantillonnage negatif impossible')
    return negative


# ============================================================
# 23. AUXILIARY LOSS
# ============================================================

class AuxiliaryLoss(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        m = cfg['model']
        self.projection = nn.Linear(m['dien_hidden'],m['d_model'])
        self.scale = m['d_model']**0.5
    def forward(self,states,history_vectors,negative_vectors,mask):
        query = self.projection(states[:,:-1]).float()
        positive = (query*history_vectors[:,1:].float()).sum(-1)/self.scale
        negative = (query*negative_vectors[:,None].float()).sum(-1)/self.scale
        valid = mask[:,:-1]&mask[:,1:]
        losses = F.softplus(-positive)+F.softplus(negative)
        return (losses*valid).sum()/valid.sum().clamp_min(1)


# ============================================================
# 24. FEATURE INTERACTION 544D
# ============================================================

class FeatureInteraction(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        m = cfg['model']
        self.likes = nn.Embedding(cfg['side_vocab'],m['side_dim'],padding_idx=0)
        self.views = nn.Embedding(cfg['side_vocab'],m['side_dim'],padding_idx=0)
        self.dimension = 4*m['d_model']+2*m['side_dim']
        self.norm = nn.LayerNorm(self.dimension)
    def forward(self,target,evolved,mean,likes,views):
        features = torch.cat([target,evolved,mean,target*evolved,self.likes(likes),self.views(views)],dim=-1)
        return self.norm(features)


# ============================================================
# 25. CROSS LAYER LOW RANK
# ============================================================

class CrossLayer(nn.Module):
    def __init__(self,dimension,rank):
        super().__init__()
        self.V = nn.Linear(dimension,rank,bias=False)
        self.U = nn.Linear(rank,dimension,bias=True)
    def forward(self,x0,x):
        return x0*self.U(self.V(x))+x


# ============================================================
# 26. CROSS NETWORK
# ============================================================

class CrossNetwork(nn.Module):
    def __init__(self,dimension,cfg):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(cfg['model']['cross_layers']):
            self.layers.append(CrossLayer(dimension,cfg['model']['cross_rank']))
    def forward(self,x0):
        x = x0
        for layer in self.layers:
            x = layer(x0,x)
        return x


# ============================================================
# 27. DEEP NETWORK
# ============================================================

class DeepNetwork(nn.Module):
    def __init__(self,dimension,cfg):
        super().__init__()
        layers = []
        for hidden in cfg['model']['deep_dims']:
            layers.extend([nn.Linear(dimension,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(cfg['model']['dropout'])])
            dimension = hidden
        self.network = nn.Sequential(*layers)
    def forward(self,x):
        return self.network(x)


# ============================================================
# 28. ASSEMBLAGE DIEN DCNV2
# ============================================================

class CTRModel(nn.Module):
    def __init__(self,embeddings,tags,negative_pool,cfg):
        super().__init__()
        self.encoder = ItemEncoder(embeddings,tags,cfg)
        self.extract = InterestExtraction(cfg)
        self.attention = TargetAttention(cfg)
        self.evolution = InterestEvolution(cfg)
        self.auxiliary = AuxiliaryLoss(cfg)
        self.interaction = FeatureInteraction(cfg)
        dimension = self.interaction.dimension
        self.cross = CrossNetwork(dimension,cfg)
        self.deep = DeepNetwork(dimension,cfg)
        self.output = nn.Linear(dimension+cfg['model']['deep_dims'][-1],1)
        self.register_buffer('negative_pool',torch.as_tensor(negative_pool,dtype=torch.long).clone())
    def forward(self,item,history,likes,views,compute_aux=False):
        # Suppression du padding final commun au batch uniquement.
        width = max(1,int(history.ne(0).sum(1).max().item()))
        history = history[:,:width]
        mask = history.ne(0)
        target = self.encoder(item)
        vectors = self.encoder(history)
        states = self.extract(vectors,mask)
        attention = self.attention(target,states,mask)
        evolved,mean = self.evolution(states,attention,mask)
        features = self.interaction(target,evolved,mean,likes,views)
        logits = self.output(torch.cat([self.cross(features),self.deep(features)],dim=-1)).squeeze(-1)
        aux = logits.new_zeros(())
        if compute_aux:
            negative = sample_negatives(history,self.negative_pool)
            aux = self.auxiliary(states,vectors,self.encoder(negative),mask)
        return logits,aux


# ============================================================
# 29. FONCTION DE PERTE TOTALE
# ============================================================

def total_loss(logits,labels,aux,weight):
    bce = F.binary_cross_entropy_with_logits(logits.float(),labels.float())
    return bce+weight*aux,bce
