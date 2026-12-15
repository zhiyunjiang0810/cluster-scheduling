"""Build the seven cutoff input streams from the unified traces."""
import os, sys, struct
from pathlib import Path
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'resource/src/pred'))
import predict as P
def export_model(m,path):
    with open(path,'wb') as f:
        f.write(struct.pack('<4sidi',b'HGB1',m.n_features_in_,m._baseline_prediction.item(),m.n_iter_))
        for (tree,) in m._predictors:
            nodes=tree.nodes
            assert not np.any(nodes['is_categorical'])
            f.write(struct.pack('<i',len(nodes)))
            for v in nodes:
                f.write(struct.pack('<idiiBd', -1 if v['is_leaf'] else v['feature_idx'],
                    v['num_threshold'],v['left'],v['right'],v['missing_go_to_left'],v['value']))

def fit(frame, dest):
    x=frame
    H,_ = P.history_features(x.submit.to_numpy(float), x.dur.to_numpy(float),
        x.orig_wait.to_numpy(float), x.user.to_numpy(np.int64), x.grp.to_numpy(np.int64),
        (x.ninst*x.gpi).to_numpy(np.int64))
    features = P.build_features(x,H)
    target = np.log1p(x.dur.to_numpy(float)).astype(np.float32)
    model = HistGradientBoostingRegressor(random_state=1,early_stopping=False)
    model.fit(features,target)
    export_model(model,dest)

def meta(a,tst):
    d = a.sort_values('finish',kind='stable')
    rec = np.rec.fromarrays([d.finish,d.user,d.grp,d.ninst*d.gpi,d.dur],
        formats='<f8,<i4,<i4,<i4,<f8')
    rec2 = np.rec.fromarrays([tst.submit,tst.dur,tst.user,tst.grp,tst.treq],
        formats='<f8,<f8,<i4,<i4,<f8')
    return struct.pack('<i',len(rec))+rec.tobytes()+rec2.tobytes()

def write(p,data,F,gbar,caps):
    rec = np.rec.fromarrays([data.submit,data.dur,data.ninst,data.gpi],formats='<f8,<f8,<i4,<i4')
    p.write_bytes(struct.pack('<di',F,len(caps))+caps.tobytes()+struct.pack('<i',len(rec))+rec.tobytes())
    p.with_suffix('.bin.train').write_bytes(struct.pack('<dd',F,gbar)+np.full(len(rec),F,dtype='<f8').tobytes())


def main():
    out=here/'inputs/cutoff_inputs'
    (out/'lgb').mkdir(parents=True,exist_ok=True)
    for trace in ['acme_kalos','acme_seren','helios_earth','helios_saturn','helios_uranus','helios_venus','pai']:
        folder=here.parent/'resource/data/unified'/trace
        orig=pd.read_csv(folder/'jobs.csv')
        arc=orig[orig.split==0].copy()
        tst=orig[orig.split==1].copy()
        arc['finish']=arc.submit+arc.dur+arc.orig_wait.clip(lower=0)
        obs=arc[arc.finish<=tst.submit.min()].copy()
        caps=pd.read_csv(folder/'nodes.csv').cap.to_numpy('<i4')
        F=obs.dur.median()
        print(trace,len(obs),len(tst),F,flush=True)
        fit(obs,out/'lgb'/(trace+'.bin'))
        # Preserve the round-trip precision of the original replay clock.
        q=pd.read_csv(folder/'jobs.csv',float_precision='round_trip')
        write(out/(trace+'.bin'),q[q.split==1],F,(arc.ninst*arc.gpi).mean(),caps)
        (out/(trace+'.meta')).write_bytes(meta(obs,tst))
if __name__=='__main__':main()
