"""共用训练、早停和预测逻辑；不在这里改变模型结构。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

def seed(value):
    torch.manual_seed(value); np.random.seed(value)

def predict(model, forward, indices, batch_size):
    model.eval(); output=[]
    with torch.no_grad():
        for lo in range(0,len(indices),batch_size): output.append(forward(indices[lo:lo+batch_size]).numpy())
    return np.concatenate(output)

def fit(model, forward, target, train_ids, validation_ids, folder, config,
        batch_size=None, learning_rate=None, scheduler_patience=5, evaluation_batch=256):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    size=batch_size or config['batch_size']; rate=learning_rate or config['learning_rate']
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=config['weight_decay'])
    scheduler=None if scheduler_patience is None else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=scheduler_patience)
    best=float('inf'); bad=0; log=[]
    for epoch in range(config['epochs']):
        model.train(); order=np.random.permutation(train_ids); total=0.
        for lo in range(0,len(order),size):
            ids=order[lo:lo+size]; optimizer.zero_grad()
            value=forward(ids); loss=nn.functional.mse_loss(value,target[ids])
            if not torch.isfinite(loss): raise ValueError('训练损失不是有限数值')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            total+=float(loss.detach())*len(ids)
        value=predict(model,forward,validation_ids,evaluation_batch)
        loss=float(np.mean((value-target[validation_ids].numpy())**2))
        if not np.isfinite(loss): raise ValueError('验证损失不是有限数值')
        if scheduler is not None: scheduler.step(loss)
        if loss<best:
            best=loss; bad=0
            temp=folder/'best.tmp'; torch.save(model.state_dict(),temp); temp.replace(folder/'best.pt')
        else: bad+=1
        log.append({'epoch':epoch+1,'train_mse':total/len(order),'validation_mse':loss})
        pd.DataFrame(log).to_csv(folder/'training.csv',index=False)
        (folder/'status.json').write_text(json.dumps({'stage':'training','epoch':epoch+1,'best_validation_mse':best},indent=2))
        print(f'{folder.name}: epoch {epoch+1}, validation MSE {loss:.6f}',flush=True)
        if bad>=config['patience']: break
    model.load_state_dict(torch.load(folder/'best.pt',weights_only=True)); model.eval()
    return model
