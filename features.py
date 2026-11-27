"""获取固定的官方权重并缓存冻结编码器特征。"""
from pathlib import Path
import hashlib,json,shutil,urllib.request,os
import numpy as np
import torch
from prepare_data import ROOT
SHA='414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78'
REV='3212e42564493f520593e5414af4367fc4b49226'

def get_features(data):
    folder=data.out/'features'; folder.mkdir(exist_ok=True)
    signature=hashlib.sha256(data.values.tobytes()+data.stations.astype('U').tobytes()+data.starts.tobytes()+np.array([data.mean,data.std]).tobytes()+str(data.config['lookback']).encode()+SHA.encode()).hexdigest()
    meta=folder/'info.json'; progress=folder/'progress.json'; cache=folder/'values.npy'
    if meta.exists() and json.loads(meta.read_text())['signature']!=signature: raise ValueError('数据或基础权重设置变化，请使用新的 output_dir')
    meta.write_text(json.dumps({'signature':signature,'weight_sha256':SHA},indent=2))
    total=data.W*data.N
    if progress.exists() and not cache.exists(): raise ValueError('特征缓存缺失，请删除 features 文件夹重新提取')
    f=np.lib.format.open_memmap(cache,mode='r+' if cache.exists() else 'w+',dtype=np.float32,shape=(total,768))
    done=json.loads(progress.read_text())['done'] if progress.exists() else 0
    if done<total:
        model_dir=Path(data.config['model_dir']); model_dir.mkdir(parents=True,exist_ok=True); weight=model_dir/'model.safetensors'
        if not weight.exists():
            temp=weight.with_suffix('.partial')
            with urllib.request.urlopen(f'https://huggingface.co/thuml/sundial-base-128m/resolve/{REV}/model.safetensors',timeout=120) as response,temp.open('wb') as out: shutil.copyfileobj(response,out)
            if hashlib.sha256(temp.read_bytes()).hexdigest()!=SHA: raise ValueError('下载权重校验失败')
            temp.replace(weight)
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=SHA: raise ValueError('基础权重校验失败')
        for src in (ROOT/'sundial/sundial-base-128m').iterdir():
            if src.suffix in ('.py','.json') and src.resolve()!=(model_dir/src.name).resolve(): shutil.copy2(src,model_dir/src.name)
        os.environ.setdefault('HF_HOME',str(data.out/'hf-cache'))
        from transformers import AutoModelForCausalLM
        backbone=AutoModelForCausalLM.from_pretrained(model_dir,trust_remote_code=True,local_files_only=True).eval()
        with torch.inference_mode():
            size=data.config['feature_batch_size']
            for lo in range(done,total,size):
                hi=min(lo+size,total)
                value=backbone.model(input_ids=data.lookback[lo:hi],use_cache=False,return_dict=True).last_hidden_state[:,-1,:]
                if not torch.isfinite(value).all(): raise ValueError('非有限时间特征')
                f[lo:hi]=value.numpy(); f.flush()
                p=progress.with_suffix('.tmp'); p.write_text(json.dumps({'done':hi,'total':total})); p.replace(progress)
                if lo==done or (hi//size)%20==0: print(f'Features {hi}/{total}',flush=True)
        del backbone
    return torch.from_numpy(np.array(f)).reshape(data.W,data.N,768)
