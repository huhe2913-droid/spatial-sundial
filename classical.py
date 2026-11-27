"""保留原表的 ARIMA 和空间 Kriging 定义。"""
import json,warnings
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from models.kriging import Kriging

def run_classical(name,data,folder):
    test=data.splits['test']; prediction=np.empty((len(test),data.N,3),np.float64)
    failures=0; unconverged=0
    if name=='kriging':
        model=Kriging(); end=int(len(data.values)*data.config['train_ratio'])
        model.fit(data.z[:end],data.coords)
    for j,wi in enumerate(test):
        start=data.starts[wi]
        for station in range(data.N):
            if name=='kriging':
                ids=np.array([i for i in range(data.N) if i!=station])
                value=model.predict(station,ids.tolist(),data.z[start-1,ids])
                # Historical Kriging export used float32 storage.
                prediction[j,station]=np.float32(value*data.std+data.mean)
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        result=ARIMA(data.values[start-data.config['lookback']:start,station].astype(float),order=(5,1,0)).fit()
                        value=result.forecast(3)
                    if not np.isfinite(value).all(): raise ValueError('预测非有限')
                    unconverged+=int(not result.mle_retvals.get('converged',True)); prediction[j,station]=value
                except Exception:
                    failures+=1; prediction[j,station]=data.values[start-1,station]
        if j%10==0: print(f'{name}: {j+1}/{len(test)} forecast origins',flush=True)
    (folder/'diagnostics.json').write_text(json.dumps({'fits':len(test)*data.N,'fallbacks':failures,'unconverged':unconverged},indent=2))
    return prediction
