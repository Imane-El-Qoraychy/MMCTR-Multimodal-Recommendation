import time
import random
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, log_loss
from ctr_model import total_loss

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def read_split(path, expected, max_history, catalog_size, side_vocab):
    cols = ['user_id','item_id','timestamp','hist_seq','label','likes_level','views_level']
    data = {}
    for name in cols:
        if name == 'hist_seq':
            data[name] = np.zeros((expected,max_history),dtype=np.int32)
        elif name in ['user_id','timestamp']:
            data[name] = np.empty(expected,dtype=np.int64)
        else:
            data[name] = np.empty(expected,dtype=np.int32)
    start = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16384,columns=cols):
        frame = batch.to_pandas()
        end = start + len(frame)
        assert end <= expected and not frame.isna().any().any()
        for name in cols:
            if name == 'hist_seq':
                values = np.stack(frame[name].to_numpy())
                assert values.shape == (len(frame),max_history)
                assert np.all((values >= 0) & (values < catalog_size))
            else:
                values = frame[name].to_numpy()
                if name == 'item_id':
                    assert np.all((values > 0) & (values < catalog_size))
                if name == 'label':
                    assert np.isin(values,[0,1]).all()
                if name in ['likes_level','views_level']:
                    assert np.all((values >= 0) & (values < side_vocab))
            data[name][start:end] = values
        start = end
    assert start == expected
    return data

def right_pad(data):
    histories = data['hist_seq']
    for start in range(0,len(histories),16384):
        block = histories[start:start+16384]
        mask = block != 0
        # Une permutation stable conserve l'ordre des articles reels.
        order = np.argsort(~mask,axis=1,kind='stable')
        block[:] = np.take_along_axis(block,order,axis=1)

class CTRDataset(Dataset):
    def __init__(self,data):
        self.data = data
    def __len__(self):
        return len(self.data['label'])
    def __getitem__(self,index):
        return (index,self.data['item_id'][index],self.data['hist_seq'][index],
                self.data['likes_level'][index],self.data['views_level'][index],
                self.data['label'][index])

def make_loaders(train,valid,cfg):
    settings = cfg['training']
    generator = torch.Generator().manual_seed(settings['seed'])
    train_loader = DataLoader(CTRDataset(train),batch_size=settings['batch_size'],
        shuffle=True,drop_last=False,num_workers=settings['num_workers'],pin_memory=True,generator=generator)
    valid_loader = DataLoader(CTRDataset(valid),batch_size=settings['eval_batch_size'],
        shuffle=False,drop_last=False,num_workers=settings['num_workers'],pin_memory=True)
    return train_loader,valid_loader

def embedding_hash(model):
    array = model.encoder.multimodal.weight.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()

def make_optimizer(model,cfg):
    parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameters.append(parameter)
    settings = cfg['training']
    optimizer = torch.optim.AdamW(parameters,lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    scaler = torch.amp.GradScaler('cuda',enabled=settings['mixed_precision'])
    return optimizer,scaler

def train_epoch(model,loader,optimizer,scaler,cfg,device):
    model.train()
    settings = cfg['training']
    totals = torch.zeros(3,device=device)
    seen = np.zeros(cfg['train_rows'],dtype=np.bool_)
    count = 0
    batches = 0
    for indices,item,hist,likes,views,labels in loader:
        row_ids = indices.numpy()
        assert len(np.unique(row_ids)) == len(row_ids) and not seen[row_ids].any()
        seen[row_ids] = True
        inputs = []
        for value in [item,hist,likes,views]:
            inputs.append(value.to(device,dtype=torch.long,non_blocking=True))
        labels = labels.to(device,dtype=torch.float32,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',enabled=settings['mixed_precision']):
            logits,aux = model(*inputs,compute_aux=True)
            loss,bce = total_loss(logits,labels,aux,settings['auxiliary_weight'])
        if not torch.isfinite(loss):
            raise RuntimeError('Loss non finie')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip'])
        scaler.step(optimizer)
        scaler.update()
        size = len(labels)
        totals += torch.stack([loss.detach(),bce.detach(),aux.detach()]).float()*size
        count += size
        batches += 1
        if batches % 500 == 0:
            print('Batches :',batches,'/',len(loader),'observations :',count,flush=True)
    assert count == cfg['train_rows'] and seen.all()
    assert batches == 6012
    values = (totals/count).cpu().tolist()
    return {'train_loss':values[0],'train_bce':values[1],'aux_loss':values[2],'train_rows':count,'train_batches':batches}

@torch.no_grad()
def evaluate(model,loader,cfg,device):
    model.eval()
    probabilities = []
    labels_all = []
    rows = []
    batches = 0
    for indices,item,hist,likes,views,labels in loader:
        inputs = []
        for value in [item,hist,likes,views]:
            inputs.append(value.to(device,dtype=torch.long,non_blocking=True))
        with torch.autocast(device_type='cuda',enabled=cfg['training']['mixed_precision']):
            logits,_ = model(*inputs,compute_aux=False)
        probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels_all.append(labels.numpy())
        rows.append(indices.numpy())
        batches += 1
    predictions = np.concatenate(probabilities)
    labels = np.concatenate(labels_all)
    row_ids = np.concatenate(rows)
    assert len(labels)==cfg['valid_rows'] and batches==167
    assert np.array_equal(row_ids,np.arange(cfg['valid_rows']))
    assert np.isfinite(predictions).all()
    return roc_auc_score(labels,predictions),log_loss(labels,predictions),predictions,labels,row_ids

def fit(model,train_loader,valid_loader,cfg,device,out):
    optimizer,scaler = make_optimizer(model,cfg)
    history = []
    best_auc = -float('inf')
    patience = 0
    started = time.perf_counter()
    for epoch in range(1,cfg['training']['epochs']+1):
        epoch_start = time.perf_counter()
        record = train_epoch(model,train_loader,optimizer,scaler,cfg,device)
        auc,loss,_,_,_ = evaluate(model,valid_loader,cfg,device)
        record.update({'epoch':epoch,'auc':float(auc),'logloss':float(loss),'seconds':time.perf_counter()-epoch_start})
        history.append(record)
        print(record,flush=True)
        if auc > best_auc:
            best_auc = auc
            patience = 0
            torch.save({'model':model.state_dict(),'epoch':epoch,'auc':float(auc)},out/'best_ctr.pt')
        else:
            patience += 1
        pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
        if patience >= cfg['training']['patience']:
            print('Early stopping :',epoch)
            break
    return pd.DataFrame(history),time.perf_counter()-started
