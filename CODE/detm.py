import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, softmax
from sklearn.metrics.pairwise import cosine_similarity

def _root_from_argv(default='v3_0'):
    for i, a in enumerate(sys.argv):
        if a == '--root' and i + 1 < len(sys.argv):
            return Path(sys.argv[i + 1]).resolve()
        if a.startswith('--root='):
            return Path(a.split('=', 1)[1]).resolve()
    return Path(os.environ.get('TRADE_DETM_ROOT', default)).resolve()

ROOT = _root_from_argv()

def set_root(path):
    global ROOT
    ROOT = Path(path).resolve()

def unbroadcast(x, shape):
    while x.ndim > len(shape): x=x.sum(0)
    for i,n in enumerate(shape):
        if n==1 and x.shape[i]!=1: x=x.sum(i,keepdims=True)
    return x.reshape(shape)

class Tensor:
    def __init__(self,data,requires_grad=False,parents=(),back=None):
        self.data=np.asarray(data,dtype=np.float64);self.requires_grad=requires_grad
        self.grad=None;self.parents=parents;self.back=back
    @staticmethod
    def as_tensor(x): return x if isinstance(x,Tensor) else Tensor(x)
    def addgrad(self,g):
        if self.requires_grad:
            self.grad=g if self.grad is None else self.grad+g
    def __add__(self,other):
        o=Tensor.as_tensor(other);r=Tensor(self.data+o.data,self.requires_grad or o.requires_grad,(self,o))
        def back(g):self.addgrad(unbroadcast(g,self.data.shape));o.addgrad(unbroadcast(g,o.data.shape))
        r.back=back;return r
    __radd__=__add__
    def __neg__(self):return self*(-1.)
    def __sub__(self,o):return self+(-Tensor.as_tensor(o))
    def __rsub__(self,o):return Tensor.as_tensor(o)+(-self)
    def __mul__(self,other):
        o=Tensor.as_tensor(other);r=Tensor(self.data*o.data,self.requires_grad or o.requires_grad,(self,o))
        def back(g):self.addgrad(unbroadcast(g*o.data,self.data.shape));o.addgrad(unbroadcast(g*self.data,o.data.shape))
        r.back=back;return r
    __rmul__=__mul__
    def __truediv__(self,o):return self*Tensor.as_tensor(o)**(-1.)
    def __rtruediv__(self,o):return Tensor.as_tensor(o)*self**(-1.)
    def __pow__(self,p):
        r=Tensor(self.data**p,self.requires_grad,(self,));r.back=lambda g:self.addgrad(g*p*self.data**(p-1));return r
    def __matmul__(self,other):
        o=Tensor.as_tensor(other);r=Tensor(self.data@o.data,self.requires_grad or o.requires_grad,(self,o))
        def back(g):self.addgrad(g@o.data.T);o.addgrad(self.data.T@g)
        r.back=back;return r
    def __getitem__(self,idx):
        r=Tensor(self.data[idx],self.requires_grad,(self,))
        def back(g):
            if self.requires_grad:
                a=np.zeros_like(self.data);np.add.at(a,idx,g);self.addgrad(a)
        r.back=back;return r
    def reshape(self,*shape):
        r=Tensor(self.data.reshape(*shape),self.requires_grad,(self,));r.back=lambda g:self.addgrad(g.reshape(self.data.shape));return r
    @property
    def T(self):
        r=Tensor(self.data.T,self.requires_grad,(self,));r.back=lambda g:self.addgrad(g.T);return r
    def sum(self,axis=None,keepdims=False):
        r=Tensor(self.data.sum(axis=axis,keepdims=keepdims),self.requires_grad,(self,))
        def back(g):
            if axis is not None and not keepdims:
                for a in sorted((axis,) if isinstance(axis,int) else axis):g=np.expand_dims(g,a)
            self.addgrad(np.broadcast_to(g,self.data.shape).copy())
        r.back=back;return r
    def exp(self):
        d=np.exp(self.data);r=Tensor(d,self.requires_grad,(self,));r.back=lambda g:self.addgrad(g*d);return r
    def log(self):
        r=Tensor(np.log(self.data),self.requires_grad,(self,));r.back=lambda g:self.addgrad(g/self.data);return r
    def tanh(self):
        d=np.tanh(self.data);r=Tensor(d,self.requires_grad,(self,));r.back=lambda g:self.addgrad(g*(1-d*d));return r
    def sigmoid(self):
        d=np.empty_like(self.data);pos=self.data>=0;d[pos]=1/(1+np.exp(-self.data[pos]));e=np.exp(self.data[~pos]);d[~pos]=e/(1+e)
        r=Tensor(d,self.requires_grad,(self,));r.back=lambda g:self.addgrad(g*d*(1-d));return r
    def softmax(self):
        d=np.exp(self.data-self.data.max(-1,keepdims=True));d/=d.sum(-1,keepdims=True)
        r=Tensor(d,self.requires_grad,(self,));r.back=lambda g:self.addgrad(d*(g-(g*d).sum(-1,keepdims=True)));return r
    def backward(self):
        nodes=[];seen=set()
        def visit(x):
            if id(x) in seen:return
            seen.add(id(x))
            for p in x.parents:visit(p)
            nodes.append(x)
        visit(self);self.grad=np.ones_like(self.data)
        for x in reversed(nodes):
            if x.grad is not None and x.back is not None:x.back(x.grad)
        
        for x in nodes:x.parents=();x.back=None

def cat(xs,axis=0):
    xs=[Tensor.as_tensor(x) for x in xs];r=Tensor(np.concatenate([x.data for x in xs],axis),any(x.requires_grad for x in xs),tuple(xs))
    cuts=np.cumsum([x.data.shape[axis] for x in xs])[:-1]
    def back(g):
        for x,q in zip(xs,np.split(g,cuts,axis=axis)):x.addgrad(q)
    r.back=back;return r

def sparse_linear(x,w):
    r=Tensor(x@w.data,w.requires_grad,(w,))
    r.back=lambda g:w.addgrad(np.asarray(x.T@g));return r

def sparse_mixture_nll(theta,beta,counts,epsilon=1e-12):
    coo=counts.tocoo();rows=coo.row;cols=coo.col;vals=coo.data
    probs=(theta.data[rows]*beta.data[:,cols].T).sum(1)
    r=Tensor(-(vals*np.log(probs+epsilon)).sum(),theta.requires_grad or beta.requires_grad,(theta,beta))
    def back(g):
        f=(-vals/(probs+epsilon))*g
        if theta.requires_grad:
            q=np.zeros_like(theta.data);np.add.at(q,rows,f[:,None]*beta.data[:,cols].T);theta.addgrad(q)
        if beta.requires_grad:
            q=np.zeros_like(beta.data);np.add.at(q.T,cols,f[:,None]*theta.data[rows]);beta.addgrad(q)
    r.back=back;return r

class DETM:
    def __init__(self,V,K,T=6,L=64,H=64,R=32,delta=.005,seed=0,embeddings=None):
        self.V=V;self.K=K;self.T=T;self.L=L;self.H=H;self.R=R;self.delta=delta;self.seed=seed
        self.rng=np.random.default_rng(seed);self.p={}
        def p(n,shape,scale=None,fill=None):
            x=np.full(shape,fill) if fill is not None else self.rng.normal(0,scale or 1/np.sqrt(shape[0]),shape)
            self.p[n]=Tensor(x,True)
        p('rho',(V,L),.1)
        if embeddings is not None:self.p['rho'].data[:]=embeddings
        p('alpha_mu',(T,K,L),.1);p('alpha_lv',(T,K,L),fill=-5.)
        p('eta_map_W',(V,R));p('eta_map_b',(1,R),fill=0.)
        p('lstm_Wx',(R,4*R));p('lstm_Wh',(R,4*R));p('lstm_b',(1,4*R),fill=0.)
        self.p['lstm_b'].data[:,R:2*R]=1.
        for n in ['eta_mu','eta_lv']:
            p(n+'_W',(R+K,K));p(n+'_b',(1,K),fill=-3. if n.endswith('lv') else 0.)
        p('theta_W1',(V+K,H));p('theta_b1',(1,H),fill=0.)
        p('theta_W2',(H,H));p('theta_b2',(1,H),fill=0.)
        for n in ['theta_mu','theta_lv']:
            p(n+'_W',(H,K));p(n+'_b',(1,K),fill=-3. if n.endswith('lv') else 0.)
        self.m={k:np.zeros_like(v.data) for k,v in self.p.items()};self.v={k:np.zeros_like(v.data) for k,v in self.p.items()};self.stepno=0
    def linear(self,x,name):return x@self.p[name+'_W']+self.p[name+'_b']
    def sample(self,mu,lv,stochastic,rng):return mu+(.5*lv).exp()*rng.normal(size=mu.data.shape) if stochastic else mu
    def kl(self,mu,lv,prior=0.,var=1.):return .5*((lv.exp()+(mu-prior)**2)/var-1.+np.log(var)-lv).sum()
    def globals(self,rnn_inp,stochastic=True,rng=None):
        rng=rng or self.rng;p=self.p;R=self.R
        alpha=[];ka=Tensor(0.)
        for t in range(self.T):
            m=p['alpha_mu'][t];lv=p['alpha_lv'][t]
            ka=ka+self.kl(m,lv,alpha[-1] if t else 0.,self.delta if t else 1.)
            alpha.append(self.sample(m,lv,stochastic,rng))
        mapped=Tensor(rnn_inp)@p['eta_map_W']+p['eta_map_b'];h=Tensor(np.zeros((1,R)));c=Tensor(np.zeros((1,R)))
        prev=Tensor(np.zeros((1,self.K)));eta=[];ke=Tensor(0.)
        for t in range(self.T):
            gates=mapped[t:t+1]@p['lstm_Wx']+h@p['lstm_Wh']+p['lstm_b']
            i=gates[:,:R].sigmoid();f=gates[:,R:2*R].sigmoid();g=gates[:,2*R:3*R].tanh();o=gates[:,3*R:].sigmoid()
            c=f*c+i*g;h=o*c.tanh();inp=cat([h,prev],1)
            mu=self.linear(inp,'eta_mu');lv=self.linear(inp,'eta_lv')
            ke=ke+self.kl(mu,lv,prev if t else 0.,self.delta if t else 1.)
            prev=self.sample(mu,lv,stochastic,rng);eta.append(prev)
        eta=cat(eta,0)
        beta=[(a@p['rho'].T).softmax() for a in alpha]
        return eta,beta,ka,ke
    def theta(self,normalized,times,eta,stochastic=True,rng=None):
        rng=rng or self.rng;prior=eta[np.asarray(times,dtype=int)]
        if sparse.issparse(normalized):
            z=(sparse_linear(normalized,self.p['theta_W1'][:self.V])+prior@self.p['theta_W1'][self.V:]+self.p['theta_b1']).tanh()
        else:
            z=(cat([Tensor(normalized),prior],1)@self.p['theta_W1']+self.p['theta_b1']).tanh()
        z=(z@self.p['theta_W2']+self.p['theta_b2']).tanh()
        mu=self.linear(z,'theta_mu');lv=self.linear(z,'theta_lv')
        return self.sample(mu,lv,stochastic,rng).softmax(),self.kl(mu,lv,prior)
    def objective(self,counts,times,rnn_inp,num_docs,stochastic=True,noise_seed=None,kl_weight=1.):
        rng=np.random.default_rng(noise_seed) if noise_seed is not None else self.rng
        if sparse.issparse(counts):
            normalized=counts.multiply(1/np.maximum(np.asarray(counts.sum(1)).ravel(),1.)[:,None]).tocsr()
        else:
            normalized=counts/np.maximum(counts.sum(1,keepdims=True),1.)
        eta,beta,ka,ke=self.globals(rnn_inp,stochastic,rng);theta,kt=self.theta(normalized,times,eta,stochastic,rng)
        nll=Tensor(0.)
        for t in range(self.T):
            ix=np.flatnonzero(times==t)
            if len(ix):
                if sparse.issparse(counts):nll=nll+sparse_mixture_nll(theta[ix],beta[t],counts[ix])
                else:nll=nll-((theta[ix]@beta[t]+1e-12).log()*counts[ix]).sum()
        nll=nll/counts.shape[0];kl=kt/counts.shape[0]+(ka+ke)/num_docs
        return nll+kl_weight*kl,{'nll':float(nll.data),'kl_theta':float(kt.data)/counts.shape[0],'kl_alpha':float(ka.data)/num_docs,'kl_eta':float(ke.data)/num_docs}
    def zero_grad(self):
        for p in self.p.values():p.grad=None
    def update(self,lr=.002,clip=5.):
        self.stepno+=1
        norm=np.sqrt(sum(float((p.grad*p.grad).sum()) for p in self.p.values() if p.grad is not None));fac=min(1.,clip/(norm+1e-12))
        for n,p in self.p.items():
            if p.grad is None:continue
            g=p.grad*fac;self.m[n]=.9*self.m[n]+.1*g;self.v[n]=.999*self.v[n]+.001*g*g
            p.data-=lr*(self.m[n]/(1-.9**self.stepno))/(np.sqrt(self.v[n]/(1-.999**self.stepno))+1e-8)
        return norm
    def predict(self,X,times,rnn_inp,batch=512):
        
        old=[p.requires_grad for p in self.p.values()]
        for p in self.p.values():p.requires_grad=False
        eta,beta,_,_=self.globals(rnn_inp,False);bs=np.stack([b.data for b in beta]);theta=[]
        for st in range(0,len(times),batch):
            c=X[st:st+batch]
            normalized=c.multiply(1/np.maximum(np.asarray(c.sum(1)).ravel(),1)[:,None]).tocsr() if sparse.issparse(c) else c/np.maximum(c.sum(1,keepdims=True),1)
            a,_=self.theta(normalized,times[st:st+batch],eta,False);theta.append(a.data)
        for p,req in zip(self.p.values(),old):p.requires_grad=req
        return np.concatenate(theta),bs,eta.data
    def save(self,path,**extra):
        np.savez_compressed(path,**{n:p.data for n,p in self.p.items()},**extra)
    def load(self,path):
        z=np.load(path)
        for n,p in self.p.items():p.data[:]=z[n]

class TiedDETM(DETM):
    def globals(self, rnn_inp, stochastic=True, rng=None):
        rng = rng or self.rng; p = self.p
        m = p['alpha_mu'][0]; lv = p['alpha_lv'][0]
        ka = self.kl(m, lv, 0., 1.)
        a = self.sample(m, lv, stochastic, rng)
        eta, ke = self._eta(rnn_inp, stochastic, rng)
        beta = [(a @ p['rho'].T).softmax()] * self.T
        return eta, beta, ka, ke

    def _eta(self, rnn_inp, stochastic, rng):
        p = self.p; R = self.R
        mapped = Tensor(rnn_inp) @ p['eta_map_W'] + p['eta_map_b']
        h = Tensor(np.zeros((1, R))); c = Tensor(np.zeros((1, R)))
        prev = Tensor(np.zeros((1, self.K))); eta = []; ke = Tensor(0.)
        for t in range(self.T):
            gates = mapped[t:t + 1] @ p['lstm_Wx'] + h @ p['lstm_Wh'] + p['lstm_b']
            i = gates[:, :R].sigmoid(); f = gates[:, R:2 * R].sigmoid(); g = gates[:, 2 * R:3 * R].tanh(); o = gates[:, 3 * R:].sigmoid()
            c = f * c + i * g; h = o * c.tanh(); inp = cat([h, prev], 1)
            mu = self.linear(inp, 'eta_mu'); lv = self.linear(inp, 'eta_lv')
            ke = ke + self.kl(mu, lv, prev if t else 0., self.delta if t else 1.)
            prev = self.sample(mu, lv, stochastic, rng); eta.append(prev)
        return cat(eta, 0), ke

class IndependentDETM(DETM):
    def globals(self, rnn_inp, stochastic=True, rng=None):
        rng = rng or self.rng; p = self.p; R = self.R
        alpha = []; ka = Tensor(0.)
        for t in range(self.T):
            m = p['alpha_mu'][t]; lv = p['alpha_lv'][t]
            ka = ka + self.kl(m, lv, 0., 1.)
            alpha.append(self.sample(m, lv, stochastic, rng))
        mapped = Tensor(rnn_inp) @ p['eta_map_W'] + p['eta_map_b']; h = Tensor(np.zeros((1, R))); c = Tensor(np.zeros((1, R)))
        prev = Tensor(np.zeros((1, self.K))); eta = []; ke = Tensor(0.)
        for t in range(self.T):
            gates = mapped[t:t + 1] @ p['lstm_Wx'] + h @ p['lstm_Wh'] + p['lstm_b']
            i = gates[:, :R].sigmoid(); f = gates[:, R:2 * R].sigmoid(); g = gates[:, 2 * R:3 * R].tanh(); o = gates[:, 3 * R:].sigmoid()
            c = f * c + i * g; h = o * c.tanh(); inp = cat([h, prev], 1)
            mu = self.linear(inp, 'eta_mu'); lv = self.linear(inp, 'eta_lv')
            ke = ke + self.kl(mu, lv, prev if t else 0., self.delta if t else 1.)
            prev = self.sample(mu, lv, stochastic, rng); eta.append(prev)
        eta = cat(eta, 0)
        beta = [(a @ p['rho'].T).softmax() for a in alpha]
        return eta, beta, ka, ke

PERIOD_LABELS = ['1995–1999', '2000–2004', '2005–2009', '2010–2014',
                 '2015–2019', '2020–2025']
N_PERIODS = len(PERIOD_LABELS)

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def boolean_column(frame, name):
    values = frame[name].astype(str).str.lower()
    assert values.isin(['true', 'false', '1', '0']).all(), name
    return values.isin(['true', '1']).to_numpy()

def aggregate(X, times, T=N_PERIODS):
    sums = np.array([np.asarray(X[times == t].sum(0)).ravel()
                     for t in range(T)], dtype=float)
    return sums / np.maximum(sums.sum(1, keepdims=True), 1.)

def load_corpus(mode):
    data = ROOT/'data'
    marker = data/'FINAL_FROZEN.json'
    if not marker.is_file():
        raise RuntimeError('Fitting/evaluation requires data/FINAL_FROZEN.json.')
    name = 'counts_joint_full.npz' if mode == 'full' else 'counts_benchmark.npz'
    vocabname = 'vocabulary_joint_full.json' if mode == 'full' else 'vocabulary_benchmark.json'
    frozen = json.loads(marker.read_text())
    for filename in ['metadata.csv', name, vocabname]:
        if filename in frozen.get('hashes', {}):
            assert sha256(data/filename)==frozen['hashes'][filename], 'Frozen hash mismatch: '+filename
    d = pd.read_csv(data/'metadata.csv', low_memory=False)
    X = sparse.load_npz(data/name).astype(np.float64).tocsr()
    assert X.shape[0] == len(d), (X.shape, len(d))
    assert d.doc_id.notna().all() and not d.doc_id.duplicated().any()
    assert np.isfinite(X.data).all() and (X.data >= 0).all()
    assert np.equal(X.data, np.floor(X.data)).all(), 'Expected integer counts.'
    times = pd.to_numeric(d.period, errors='raise').to_numpy(dtype=int)
    assert ((times >= 0) & (times < N_PERIODS)).all(), 'No implicit period imputation.'
    eligible = boolean_column(d, 'eligible_primary' if mode == 'full' else 'eligible_benchmark')
    fit = eligible.copy()
    if mode == 'benchmark':
        assert set(d.loc[eligible, 'split']).issubset({'train', 'validation', 'test'})
        fit &= d.split.eq('train').to_numpy()
    assert fit.any()
    retained_lengths = np.asarray(X.sum(1)).ravel()
    if mode == 'full':
        assert (retained_lengths[fit] > 0).all()
    if mode == 'full':
        assert set(times[fit]) == set(range(N_PERIODS)), 'Joint fit must cover six periods.'
    info = {'metadata_sha256': sha256(data/'metadata.csv'),
            'counts_file': name, 'counts_sha256': sha256(data/name),
            'vocabulary_file': vocabname, 'vocabulary_sha256': sha256(data/vocabname),
            'freeze_marker_sha256': sha256(marker),
            'doc_ids_sha256': hashlib.sha256('\n'.join(d.doc_id.astype(str)).encode()).hexdigest(),
            'eligible_mask_sha256': array_hash(eligible), 'fit_mask_sha256': array_hash(fit),
            'period_index_sha256': array_hash(times), 'rows': len(d),
            'eligible_documents': int(eligible.sum()), 'fit_documents': int(fit.sum()),
            'eligible_zero_retained_count_documents': int(np.sum(eligible & (retained_lengths == 0))),
            'fit_zero_retained_count_documents': int(np.sum(fit & (retained_lengths == 0))),
            'fit_period_counts': {str(t): int(np.sum(fit & (times == t))) for t in range(N_PERIODS)},
            'periods_without_fitting_documents': [t for t in range(N_PERIODS) if not np.any(fit & (times == t))],
            'fit_split_counts': d.loc[fit, 'split'].value_counts().to_dict(),
            'fit_treaties': int(d.loc[fit, 'treaty_id'].nunique()),
            'n_periods': N_PERIODS, 'period_labels': PERIOD_LABELS}
    return d, X, times, eligible, fit, info

def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name+'.partial.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)

def write_outputs(path, model, X, times, agg, d, eligible, fit, epoch):
    theta, beta, eta = model.predict(X, times, agg)
    assert np.isfinite(theta).all() and np.isfinite(beta).all()
    assert np.allclose(theta.sum(1), 1., atol=1e-10)
    assert np.allclose(beta.sum(-1), 1., atol=1e-10)
    atomic_npz(path, theta=theta.astype('float32'), beta=beta.astype('float32'),
               eta=eta.astype('float32'), doc_ids=d.doc_id.to_numpy(str),
               period_index=times, eligible_mask=eligible, fit_mask=fit,
               epoch=np.array(epoch), period_labels=np.asarray(PERIOD_LABELS))

COMPLETION_SEED = 20261122

def load_model(prefix):
    meta = json.loads(Path(str(prefix)+'_metadata.json').read_text())
    m = DETM(meta['vocab'], meta['k'], T=meta['n_periods'], L=meta['embedding'],
             H=meta['hidden'],R=meta['eta_hidden'],delta=meta['delta'],seed=meta['seed'])
    m.load(str(prefix)+'_parameters.npz')
    with np.load(str(prefix)+'_parameters.npz') as z:
        agg = z['rnn_input'].copy()
    return m, meta, agg

def completion(m, X, times, agg, seed=COMPLETION_SEED, observed=None, heldout=None):
    if observed is None:
        assert heldout is None
        rng = np.random.default_rng(seed)
        obs = X.copy()
        obs.data = rng.binomial(X.data.astype(int),.5).astype(float)
        obs.eliminate_zeros()
        held = X-obs
    else:
        obs, held = observed, heldout
        assert obs.shape == held.shape == X.shape
        assert (obs+held-X).nnz == 0
    valid = (np.asarray(obs.sum(1)).ravel()>0)&(np.asarray(held.sum(1)).ravel()>0)
    theta, beta, _ = m.predict(obs,times,agg)
    scores = np.full(X.shape[0],np.nan)
    for t in range(m.T):
        ix = np.flatnonzero((times==t)&valid)
        if not len(ix):
            continue
        c = held[ix].tocoo()
        probs = (theta[ix][c.row]*beta[t,:,c.col]).sum(1)
        losses = np.bincount(c.row,weights=-c.data*np.log(np.clip(probs,1e-12,1)),minlength=len(ix))
        scores[ix] = losses/np.asarray(held[ix].sum(1)).ravel()
    return scores, valid

def cmd_evaluate(argv):
    p = argparse.ArgumentParser()
    p.add_argument('prefix')
    args = p.parse_args(argv)
    prefix = Path(args.prefix)
    m, meta, agg = load_model(prefix)
    assert meta['status']=='complete'
    assert meta['mode']=='benchmark', 'Completion evaluation is reserved for the training-only benchmark fit.'
    d, X, times, eligible, fit, corpus = load_corpus(meta['mode'])
    for name in ['metadata_sha256','counts_sha256','fit_mask_sha256','doc_ids_sha256']:
        assert meta[name]==corpus[name], name
    shared = ROOT/'results/validation'
    obs_path, held_path = shared/'completion_observed.npz', shared/'completion_heldout.npz'
    assert obs_path.exists() and held_path.exists(), 'Persisted shared completion halves required.'
    scores, valid = completion(m,X,times,agg,observed=sparse.load_npz(obs_path),heldout=sparse.load_npz(held_path))
    q = d[['doc_id','treaty_id','split']].copy()
    q['eligible_benchmark'] = eligible
    q['completion_nll'] = scores
    q['nonempty_halves'] = valid
    q.to_csv(str(prefix)+'_completion.csv',index=False)
    result = {'seed':COMPLETION_SEED,'split_process':'binomial(whole frozen aligned CSR data, .5), observed inference only; no resampling',
              'score':'mean token NLL within article, then equal articles within treaty, then equal treaties',
              'predictive_method':'deterministic posterior-mean plug-in; probability clipped to [1e-12,1]',
              'eligible_documents':int(eligible.sum()),'all_rows':len(q)}
    for split in ['train','validation','test']:
        c = q[eligible & q.split.eq(split)]
        result[split] = {'treaties':int(c.treaty_id.nunique()),'articles':len(c),
            'empty_halves_excluded':int((~c.nonempty_halves).sum()),
            'valid_articles':int(c.nonempty_halves.sum()),
            'treaty_macro_nll':float(c.groupby('treaty_id').completion_nll.mean().mean())}
    atomic_json(str(prefix)+'_completion_summary.json',result)
    print(json.dumps(result,indent=2))

def npmi(beta, counts, n=10):
    top = np.argsort(beta,axis=1)[:,-n:]
    terms = np.unique(top)
    binary = (counts[:,terms]>0).astype(float)
    df = np.asarray(binary.mean(0)).ravel()
    co = (binary.T@binary).toarray()/counts.shape[0]
    lookup = dict(zip(terms,range(len(terms))))
    per_topic = []
    for topic in top:
        pair = []
        for a in range(n):
            for b in range(a):
                i,j = lookup[topic[a]],lookup[topic[b]]
                p = co[i,j]
                pair.append(np.log(p/(df[i]*df[j]))/-np.log(p) if 0<p<1
                            else (-1. if p==0 else 0.))
        per_topic.append(float(np.mean(pair)))
    return float(np.mean(per_topic)),float(len(terms)/top.size),per_topic

def cmd_quality(argv):
    r = ROOT/'model/runs'
    rows, convergence, stability, integrity, prevalence_changes = [],[],[],[],[]
    cache = {}
    for file in sorted(r.glob('*_metadata.json')):
        m = json.loads(file.read_text())
        if m['status']!='complete':
            continue
        tag = m['tag']
        if m['mode'] not in cache:
            cache[m['mode']] = load_corpus(m['mode'])
        d,X,times,eligible,fit,corpus = cache[m['mode']]
        for name in ['metadata_sha256','counts_sha256','vocabulary_sha256',
                     'doc_ids_sha256','fit_mask_sha256','period_index_sha256']:
            assert m[name] == corpus[name], 'Stale corpus fingerprint: '+name
        z = np.load(r/f'{tag}_outputs.npz')
        assert np.array_equal(z['doc_ids'],d.doc_id.to_numpy(str))
        assert np.array_equal(z['fit_mask'],fit)
        assert np.array_equal(z['period_index'],times)
        beta = z['beta'].mean(0)
        theta = z['theta']
        assert np.isfinite(theta).all() and np.isfinite(z['beta']).all()
        assert np.allclose(theta.sum(1),1,atol=2e-6)
        assert np.allclose(z['beta'].sum(-1),1,atol=2e-6)
        coh,div,pertopic = npmi(beta,X[fit])
        vocab = json.loads((ROOT/'data'/corpus['vocabulary_file']).read_text())
        words = []
        for period, state in [(-1,beta)]+list(enumerate(z['beta'])):
            for k, distribution in enumerate(state):
                for rank,index in enumerate(np.argsort(distribution)[::-1][:20],1):
                    words.append({'topic':k+1,'period':period,'rank':rank,
                                  'term':vocab[index],'probability':float(distribution[index])})
        pd.DataFrame(words).to_csv(r/f'{tag}_top_words.csv',index=False)
        mass = theta[fit].mean(0)
        q = {'tag':tag,'k':m['k'],'seed':m['seed'],'mode':m['mode'],
             'warmstart':m['warmstart'],'fit_documents':int(fit.sum()),
             'training_npmi10':coh,'diversity10':div,
             'minimum_mean_topic_mass':float(mass.min()),
             'maximum_mean_topic_mass':float(mass.max()),
             'topics_with_mean_mass_above_one_percent':int(np.sum(mass>.01)),
             'effective_topics_from_mean_mass':float(np.exp(-(mass*np.log(mass+1e-12)).sum()))}
        if m['mode']=='benchmark':
            q['validation_npmi10'] = npmi(beta,X[eligible & d.split.eq('validation').to_numpy()])[0]
        rows.append(q)
        pd.DataFrame({'topic':np.arange(1,m['k']+1),'npmi10':pertopic,
                      'mean_document_topic_mass':mass,'mean_mass_above_one_percent':mass>.01}).to_csv(r/f'{tag}_topic_coherence.csv',index=False)
        for epoch in [50,100]:
            cp = r/f'{tag}_epoch{epoch}_outputs.npz'
            if cp.exists():
                a = np.load(cp)
                assert np.array_equal(a['doc_ids'],z['doc_ids'])
                sim = cosine_similarity(a['beta'].mean(0),beta)
                convergence.append({'tag':tag,'checkpoint_epoch':epoch,
                    'final_epoch':m['epoch_completed'],
                    'mean_same_component_cosine':float(np.diag(sim).mean()),
                    'mean_document_theta_l1':float(np.abs(a['theta'][fit]-theta[fit]).sum(1).mean())})
                if epoch == 100:
                    
                    
                    means=[]
                    for values in [a['theta'],theta]:
                        table=pd.DataFrame(np.asarray(values[fit],dtype=np.float64),columns=np.arange(1,m['k']+1))
                        table['treaty_id']=d.loc[fit,'treaty_id'].to_numpy()
                        table['period']=times[fit]
                        means.append(table.groupby(['period','treaty_id']).mean().groupby('period').mean())
                    old,new=means
                    for period in new.index:
                        for topic in new.columns:
                            change=100*float(new.loc[period,topic]-old.loc[period,topic])
                            prevalence_changes.append({'tag':tag,'mode':m['mode'],
                                'checkpoint_epoch':100,'final_epoch':m['epoch_completed'],
                                'period':int(period),'topic':int(topic),
                                'checkpoint_prevalence':float(old.loc[period,topic]),
                                'final_prevalence':float(new.loc[period,topic]),
                                'change_percentage_points':change,
                                'absolute_change_percentage_points':abs(change)})
        integrity.append({'tag':tag,'n_rows':len(d),'beta_shape':list(z['beta'].shape),
                          'theta_shape':list(theta.shape),'epoch':int(z['epoch']),
                          'all_probabilities_finite_and_normalized':True,
                          'outputs_sha256':sha256(r/f'{tag}_outputs.npz'),
                          'parameters_sha256':sha256(r/f'{tag}_parameters.npz')})
    q = pd.DataFrame(rows)
    q.to_csv(ROOT/'model/model_quality.csv',index=False)
    if len(q):
        selected = q[(q['mode']=='full')&(q.k==16)&(q.warmstart=='nmf')].tag.tolist()
        for i,a in enumerate(selected):
            ba = np.load(r/f'{a}_outputs.npz')['beta'].mean(0)
            for b in selected[i+1:]:
                bb = np.load(r/f'{b}_outputs.npz')['beta'].mean(0)
                sim = cosine_similarity(ba,bb)
                ia,ib = linear_sum_assignment(-sim)
                stability.append({'run_a':a,'run_b':b,'aligned_mean_cosine':float(sim[ia,ib].mean())})
    pd.DataFrame(stability).to_csv(ROOT/'model/seed_stability.csv',index=False)
    pd.DataFrame(convergence).to_csv(ROOT/'model/checkpoint_convergence.csv',index=False)
    changes=pd.DataFrame(prevalence_changes)
    changes.to_csv(ROOT/'model/checkpoint_prevalence_changes.csv',index=False)
    summaries=[]
    if len(changes):
        for tag,run in changes.groupby('tag'):
            for axis in ['overall','topic','period']:
                groups=[('all',run)] if axis=='overall' else run.groupby(axis)
                for value,part in groups:
                    summaries.append({'tag':tag,'mode':part['mode'].iloc[0],
                        'checkpoint_epoch':100,'final_epoch':int(part.final_epoch.iloc[0]),
                        'axis':axis,'axis_value':value,
                        'maximum_absolute_change_percentage_points':float(part.absolute_change_percentage_points.max()),
                        'mean_absolute_change_percentage_points':float(part.absolute_change_percentage_points.mean()),
                        'weighting':'equal articles within treaty_id, equal treaty_id within period; fitting cohort'})
    pd.DataFrame(summaries).to_csv(ROOT/'model/checkpoint_prevalence_summary.csv',index=False)
    atomic_json(ROOT/'model/output_integrity.json',integrity)
    print(q.to_string(index=False))

def period_shares(theta,d,times,fit):
    table=pd.DataFrame(np.asarray(theta[fit],dtype=np.float64))
    table['treaty_id']=d.loc[fit,'treaty_id'].to_numpy()
    table['period']=times[fit]
    return table.groupby(['period','treaty_id']).mean().groupby('period').mean().to_numpy()

def cmd_seeds(argv):
    d,X,times,eligible,fit,corpus=load_corpus('full')
    vocab=np.array(json.loads((ROOT/'data'/corpus['vocabulary_file']).read_text()))
    loaded={}
    for seed in [0,1,2]:
        tag=f'DETM_structured_full_k16_s{seed}_nmf'
        prefix=ROOT/'model/runs'/tag
        m=json.loads(Path(str(prefix)+'_metadata.json').read_text())
        assert m['status']=='complete' and m['epoch_completed']==150
        for key in ['metadata_sha256','counts_sha256','vocabulary_sha256','fit_mask_sha256']:
            assert m[key]==corpus[key], key
        z=np.load(str(prefix)+'_outputs.npz')
        assert np.array_equal(z['doc_ids'],d.doc_id.to_numpy(str))
        assert np.array_equal(z['fit_mask'],fit)
        loaded[seed]={'beta':z['beta'].mean(0),'shares':period_shares(z['theta'],d,times,fit),
                      'output_sha256':sha256(str(prefix)+'_outputs.npz')}
    words=lambda b,k:' '.join(vocab[np.argsort(b[k])[::-1][:20]])
    primary=loaded[0]
    aligns=[]
    prevalence=[]
    changes=[]
    pair_summaries=[]
    for k in range(16):
        for period,value in enumerate(primary['shares'][:,k]):
            prevalence.append({'seed':0,'primary_topic':k+1,'native_topic':k+1,
                               'period':period,'prevalence':float(value)})
    for seed in [1,2]:
        other=loaded[seed]
        sim=cosine_similarity(primary['beta'],other['beta'])
        ii,jj=linear_sum_assignment(-sim)
        mapping=dict(zip(ii,jj))
        for k in range(16):
            j=int(mapping[k])
            alternatives=np.argsort(sim[k])[::-1]
            best,second=map(int,alternatives[:2])
            column_alternative=float(np.max(np.delete(sim[:,j],k)))
            aligns.append({'seed':seed,'primary_topic':k+1,'matched_native_topic':j+1,
                'assigned_cosine':float(sim[k,j]),'row_best_native_topic':best+1,
                'row_best_cosine':float(sim[k,best]),'row_second_native_topic':second+1,
                'row_second_cosine':float(sim[k,second]),
                'row_best_second_gap':float(sim[k,best]-sim[k,second]),
                'assigned_minus_row_best':float(sim[k,j]-sim[k,best]),
                'assigned_is_row_best':j==best,
                'assigned_minus_best_competing_primary_for_column':float(sim[k,j])-column_alternative,
                'primary_top20':words(primary['beta'],k),'matched_top20':words(other['beta'],j)})
            for period,value in enumerate(other['shares'][:,j]):
                prevalence.append({'seed':seed,'primary_topic':k+1,'native_topic':j+1,
                                   'period':period,'prevalence':float(value)})
            for start,label in [(0,'1995–1999 to 2020–2025'),(3,'2010–2014 to 2020–2025')]:
                old0,new0=primary['shares'][start,k],primary['shares'][-1,k]
                oldj,newj=other['shares'][start,j],other['shares'][-1,j]
                change0,changej=100*(new0-old0),100*(newj-oldj)
                changes.append({'seed':seed,'primary_topic':k+1,'matched_native_topic':j+1,
                    'span':label,'assigned_cosine':float(sim[k,j]),
                    'primary_start_prevalence':float(old0),'primary_final_prevalence':float(new0),
                    'matched_start_prevalence':float(oldj),'matched_final_prevalence':float(newj),
                    'primary_change_pp':float(change0),'matched_change_pp':float(changej),
                    'matched_minus_primary_change_pp':float(changej-change0),
                    'same_direction':bool(np.sign(change0)==np.sign(changej))})
        pair_summaries.append({'seed':seed,'primary_seed':0,
            'global_Hungarian_mean_cosine':float(sim[ii,jj].mean()),
            'minimum_assigned_cosine':float(sim[ii,jj].min()),
            'assigned_row_best_count':int(sum(mapping[k]==np.argmax(sim[k]) for k in range(16))),
            'component_count':16})
    out=ROOT/'model'
    pd.DataFrame(aligns).to_csv(out/'seed_topic_alignment.csv',index=False)
    pd.DataFrame(prevalence).to_csv(out/'seed_aligned_period_prevalence.csv',index=False)
    cc=pd.DataFrame(changes)
    cc.to_csv(out/'seed_endpoint_changes.csv',index=False)
    direction=[]
    for (seed,span),part in cc.groupby(['seed','span']):
        direction.append({'seed':int(seed),'span':span,
            'same_direction_components':int(part.same_direction.sum()),'components':len(part),
            'maximum_absolute_change_difference_pp':float(part.matched_minus_primary_change_pp.abs().max())})
    summary={'primary_seed':0,'primary_fixed_before_outputs':True,
        'method':'Hungarian alignment on cosine similarity of equally time-averaged beta',
        'weighting':'equal articles within treaty_id, then equal treaty_id within period; full fitting mask',
        'corpus_counts_sha256':corpus['counts_sha256'],
        'source_outputs_sha256':{str(seed):a['output_sha256'] for seed,a in loaded.items()},
        'pair_summaries':pair_summaries,'endpoint_direction_summaries':direction,
        'caveats':[
            'Unaligned latent components have no intrinsic cross-seed identity.',
            'Global one-to-one lexical matching may pair nonlocal best choices or conceal topic splits and merges.',
            'Alternative row and column matches are reported as continuous cosine gaps; a high cosine does not establish identical legal meaning.',
            'Matched prevalence differences are descriptive sensitivity diagnostics, not independent replications, legal truth labels or confidence intervals.',
            'No fit, seed, topic count, checkpoint or substantive interpretation was selected by this diagnostic.']}
    atomic_json(out/'seed_interpretation_summary.json',summary)
    print(json.dumps(summary,indent=2))

KNOWN_FORMAT_TERMS = ['oj','eli','http','https','www','europa','agree_internation']

def cmd_source_format(argv):
    p=argparse.ArgumentParser()
    p.add_argument('prefix')
    a=p.parse_args(argv)
    prefix=Path(a.prefix)
    meta=json.loads(Path(str(prefix)+'_metadata.json').read_text())
    d,X,times,eligible,fit,corpus=load_corpus(meta['mode'])
    for name in ['metadata_sha256','counts_sha256','vocabulary_sha256']:
        assert meta[name]==corpus[name], name
    z=np.load(str(prefix)+'_outputs.npz')
    assert np.array_equal(z['doc_ids'],d.doc_id.to_numpy(str))
    vocab=json.loads((ROOT/'data'/corpus['vocabulary_file']).read_text())
    lookup={word:i for i,word in enumerate(vocab)}
    retained=[word for word in KNOWN_FORMAT_TERMS if word in lookup]
    indices=[lookup[word] for word in retained]
    mass=z['beta'][:,:,indices].sum(-1)
    report={'tag':meta['tag'],'epoch':int(z['epoch']),
        'metadata_sha256':corpus['metadata_sha256'],'counts_sha256':corpus['counts_sha256'],
        'screened_terms':KNOWN_FORMAT_TERMS,'screened_terms_in_vocabulary':retained,
        'fit_count_by_term':{word:int(X[fit,lookup[word]].sum()) for word in retained},
        'maximum_screened_term_probability_mass_any_state':float(mass.max()),
        'maximum_screened_term_mass_by_period':mass.max(1).tolist(),
        'interpretation':'Known-term source-format screen only; no claim that all potential noise has been excluded.'}
    atomic_json(str(prefix)+f'_source_format_epoch{int(z["epoch"])}.json',report)
    terms=[]
    for t,beta in enumerate(z['beta']):
        for k,row in enumerate(beta):
            terms.append({'period':t,'topic':k+1,
                'top20_terms':' '.join(vocab[i] for i in np.argsort(row)[::-1][:20])})
    pd.DataFrame(terms).to_csv(str(prefix)+f'_decoder_epoch{int(z["epoch"])}.csv',index=False)
    print(json.dumps(report,indent=2))

VARIANTS = {'primary': DETM, 'standard': DETM, 'static': DETM, 'tied': TiedDETM,
            'exclude_ca': DETM, 'light': DETM, 'independent': IndependentDETM}

def nmf_initialize(model, trainX, k, embedding, seed, rng, T):
    from sklearn.decomposition import NMF
    z = trainX.multiply(1/np.maximum(np.asarray(trainX.sum(1)).ravel(), 1)[:, None]).tocsr()
    nmf = NMF(k, init='nndsvda', random_state=seed, max_iter=150)
    nmf.fit(z)
    b = nmf.components_+1e-5
    b /= b.sum(1, keepdims=True)
    lb = np.log(b)
    lb -= lb.mean(1, keepdims=True)
    u, s, vh = np.linalg.svd(lb, full_matrices=False)
    rank = min(k, embedding)
    am = u[:, :rank]*np.sqrt(s[:rank])
    rho = vh[:rank].T*np.sqrt(s[:rank])
    model.p['rho'].data[:] = rng.normal(0, .01, model.p['rho'].data.shape)
    model.p['rho'].data[:, :rank] = rho
    for t in range(T):
        model.p['alpha_mu'].data[t] = rng.normal(0, .001, (k, embedding))
        model.p['alpha_mu'].data[t, :, :rank] = am
    return b, int(nmf.n_iter_)

def train_args(argv):
    p = argparse.ArgumentParser(prog='detm.py train')
    p.add_argument('--variant', choices=sorted(VARIANTS), default='primary',
                   help='primary: the archived configuration, written to model/runs; '
                        'other variants are written to model/runs_revision')
    p.add_argument('--mode', choices=['full', 'benchmark'], default='full')
    for name, typ, default in [('k', int, 16), ('seed', int, 0), ('epochs', int, 150),
                               ('lr', float, .002), ('batch', int, 512), ('hidden', int, 64),
                               ('embedding', int, 64), ('eta-hidden', int, 32), ('delta', float, .005)]:
        p.add_argument('--'+name, type=typ, default=default)
    p.add_argument('--tag', default='')
    p.add_argument('--warmstart', choices=['none', 'nmf'], default='nmf')
    return p.parse_args(argv)

def prepare_fit(args):
    d, X, times_real, eligible, fit, corpus = load_corpus(args.mode)
    if args.variant == 'light':
        assert args.mode == 'full'
        frozen = json.loads((ROOT/'data/FINAL_FROZEN.json').read_text())['hashes']
        for f in ['counts_joint_light_boilerplate.npz', 'vocabulary_joint_light_boilerplate.json']:
            assert sha256(ROOT/'data'/f) == frozen[f], f
        X = sparse.load_npz(ROOT/'data/counts_joint_light_boilerplate.npz').astype(np.float64).tocsr()
        assert X.shape[0] == len(d)
        nonzero = np.asarray(X.sum(1)).ravel() > 0
        corpus['light_fit_rows_dropped_zero_length'] = int((fit & ~nonzero).sum())
        fit = fit & nonzero
    if args.variant == 'exclude_ca':
        ca = boolean_column(d, 'is_continuity') | boolean_column(d, 'is_accession')
        corpus['excluded_fit_rows'] = int((fit & ca).sum())
        fit = fit & ~ca
    T = 1 if args.variant == 'static' else N_PERIODS
    times = np.zeros_like(times_real) if args.variant == 'static' else times_real
    return d, X, times_real, times, eligible, fit, corpus, T

def cmd_train(argv):
    args = train_args(argv)
    primary = args.variant == 'primary'
    d, X, times_real, times, eligible, fit, corpus, T = prepare_fit(args)
    ix = np.flatnonzero(fit)
    rng = np.random.default_rng(args.seed)
    model = VARIANTS[args.variant](X.shape[1], args.k, T=T, L=args.embedding, H=args.hidden,
                                   R=args.eta_hidden, delta=args.delta, seed=args.seed)
    trainX, trainT = X[ix], times[ix]
    agg = aggregate(trainX, trainT, T=T)
    if primary:
        suffix = '_nmf' if args.warmstart == 'nmf' else '_random'
        tag = args.tag or f'DETM_structured_{args.mode}_k{args.k}_s{args.seed}'+suffix
        out = ROOT/'model/runs'
    else:
        assert args.warmstart == 'nmf', 'Revision variants use the NMF initialization.'
        tag = args.tag or f'REV_{args.variant}_{args.mode}_k{args.k}_s{args.seed}_d{args.delta:g}'
        out = ROOT/'model/runs_revision'
    out.mkdir(parents=True, exist_ok=True)
    prefix = out/tag
    if Path(str(prefix)+'_metadata.json').exists():
        raise FileExistsError('Preserve completed experiments: '+str(prefix))
    t0 = time.time()
    metadata = {**vars(args), **corpus, 'tag': tag, 'vocab': X.shape[1], 'n_periods_model': T,
        'fit_documents_variant': int(fit.sum()),
        'implementation': 'Independent NumPy reverse-mode implementation of the DETM inference architecture',
        'training_rng': 'NumPy default_rng', 'dtype': 'float64 training; float32 saved probabilities',
        'embedding_mode': 'jointly learned; no external pretrained embeddings',
        'q_alpha': 'Gaussian mean field',
        'q_eta': 'one-layer LSTM + autoregressive Gaussian structured inference',
        'q_theta': 'two tanh layers Gaussian amortized inference',
        'likelihood_epsilon': 1e-12, 'kl_annealing': False, 'dropout': 0.,
        'forget_gate_bias': 1., 'gradient_clip_norm': 5.,
        'rnn_input': 'token-weighted normalized period count bag; fitting documents only',
        'inference': 'deterministic posterior-mean plug-in',
        'checkpoint_selection': 'fixed final epoch; no validation-driven selection',
        'primary_configuration': primary and args.mode == 'full' and args.k == 16 and args.seed == 0 and args.warmstart == 'nmf',
        'source_sha256': {Path(__file__).name: sha256(__file__)},
        'status': 'running', 'epoch_completed': 0}
    atomic_json(str(prefix)+'_metadata.json', metadata)
    if args.warmstart == 'nmf':
        b, iterations = nmf_initialize(model, trainX, args.k, args.embedding, args.seed, rng, T)
        if primary:
            atomic_npz(str(prefix)+'_initialization.npz', nmf_beta=b)
        else:
            atomic_npz(str(prefix)+'_init.npz', alpha_mu=model.p['alpha_mu'].data.copy(), rho=model.p['rho'].data.copy())
        metadata['initialization'] = 'NMF decoder initialization only; no document assignments used as inference labels'
        metadata['nmf_iterations'] = iterations
    else:
        metadata['initialization'] = 'random decoder and independently initialized inference networks'
    log = []
    for epoch in range(1, args.epochs+1):
        inds = rng.permutation(len(ix))
        tot = {key: 0. for key in ['loss', 'nll', 'kl_theta', 'kl_alpha', 'kl_eta', 'gradient_norm']}
        seen = 0
        for st in range(0, len(ix), args.batch):
            q = inds[st:st+args.batch]
            model.zero_grad()
            loss, diagnostics = model.objective(trainX[q], trainT[q], agg, len(ix), True)
            if not np.isfinite(loss.data):
                raise FloatingPointError((epoch, st, diagnostics))
            loss.backward()
            norm = model.update(args.lr, clip=5.)
            diagnostics.update(loss=float(loss.data), gradient_norm=norm)
            for key in tot:
                tot[key] += diagnostics[key]*len(q)
            seen += len(q)
        row = {'epoch': epoch, **{key: value/seen for key, value in tot.items()},
               'elapsed_seconds': time.time()-t0}
        log.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            temporary = Path(str(prefix)+'_training.csv.partial')
            pd.DataFrame(log).to_csv(temporary, index=False)
            temporary.replace(str(prefix)+'_training.csv')
            if primary:
                temporary = Path(str(prefix)+'_parameters.partial.npz')
                model.save(temporary, rnn_input=agg)
                temporary.replace(str(prefix)+'_parameters.npz')
                write_outputs(str(prefix)+'_outputs.npz', model, X, times, agg, d, eligible, fit, epoch)
                if epoch in [50, 100]:
                    import shutil
                    shutil.copy2(str(prefix)+'_outputs.npz', str(prefix)+f'_epoch{epoch}_outputs.npz')
                    shutil.copy2(str(prefix)+'_parameters.npz', str(prefix)+f'_epoch{epoch}_parameters.npz')
                metadata.update(epoch_completed=epoch, fit_seconds=time.time()-t0,
                                status='complete' if epoch == args.epochs else 'running')
                atomic_json(str(prefix)+'_metadata.json', metadata)
            print(json.dumps(row), flush=True)
    if not primary:
        model.save(str(prefix)+'_parameters.npz', rnn_input=agg)
        theta, beta, eta = model.predict(X, times, agg)
        assert np.isfinite(theta).all() and np.allclose(theta.sum(1), 1, atol=1e-8)
        atomic_npz(str(prefix)+'_outputs.npz', theta=theta.astype('float32'), beta=beta.astype('float32'),
                   eta=eta.astype('float32'), doc_ids=d.doc_id.to_numpy(str), period_index=times_real,
                   eligible_mask=eligible, fit_mask=fit, epoch=np.array(args.epochs))
        if args.mode == 'benchmark':
            shared = ROOT/'results/validation'
            scores, valid = completion(model, X, times, agg,
                                       observed=sparse.load_npz(shared/'completion_observed.npz'),
                                       heldout=sparse.load_npz(shared/'completion_heldout.npz'))
            q = d[['doc_id', 'treaty_id', 'split']].copy()
            q['eligible_benchmark'] = eligible
            q['completion_nll'] = scores
            q['nonempty_halves'] = valid
            q.to_csv(str(prefix)+'_completion.csv', index=False)
            c = q[eligible & q.split.eq('test') & q.nonempty_halves]
            metadata['test_treaty_macro_nll'] = float(c.groupby('treaty_id').completion_nll.mean().mean())
            metadata['test_article_mean_nll'] = float(c.completion_nll.mean())
        metadata.update(status='complete', epoch_completed=args.epochs, fit_seconds=time.time()-t0, final=log[-1])
        atomic_json(str(prefix)+'_metadata.json', metadata)
    print('COMPLETE '+tag, flush=True)

def cmd_save_init(argv):
    args = train_args(['--variant', 'primary'] + list(argv))
    d, X, times_real, times, eligible, fit, corpus, T = prepare_fit(args)
    ix = np.flatnonzero(fit)
    rng = np.random.default_rng(args.seed)
    model = DETM(X.shape[1], args.k, T=T, L=args.embedding, H=args.hidden,
                 R=args.eta_hidden, delta=args.delta, seed=args.seed)
    nmf_initialize(model, X[ix], args.k, args.embedding, args.seed, rng, T)
    out = ROOT/'model/runs_revision'
    out.mkdir(parents=True, exist_ok=True)
    atomic_npz(out/f'PRIMARY_s{args.seed}_init.npz', alpha_mu=model.p['alpha_mu'].data.copy(), rho=model.p['rho'].data.copy())
    print('saved', out/f'PRIMARY_s{args.seed}_init.npz')

SUITE = [('full', 16, 0, 'nmf'), ('benchmark', 16, 0, 'nmf'), ('full', 16, 1, 'nmf'),
         ('full', 16, 2, 'nmf'), ('full', 24, 0, 'nmf'), ('full', 8, 0, 'nmf'),
         ('full', 16, 0, 'none')]

def cmd_suite(argv):
    a = argparse.ArgumentParser(prog='detm.py suite')
    a.add_argument('--parallel', type=int, default=3)
    a.add_argument('--omit-random', action='store_true')
    args = a.parse_args(argv)
    assert (ROOT/'data/FINAL_FROZEN.json').exists(), 'No fitting before freeze.'
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    runs = ROOT/'model/runs'
    runs.mkdir(parents=True, exist_ok=True)
    waiting = list(SUITE[:-1] if args.omit_random else SUITE)
    active = []
    while waiting or active:
        while waiting and len(active) < args.parallel:
            mode, k, seed, warm = waiting.pop(0)
            suffix = 'nmf' if warm == 'nmf' else 'random'
            tag = f'DETM_structured_{mode}_k{k}_s{seed}_{suffix}'
            meta = runs/f'{tag}_metadata.json'
            if meta.exists():
                state = json.loads(meta.read_text())
                if state['status'] == 'complete' and state['epoch_completed'] == 150:
                    corpus = load_corpus(mode)[-1]
                    for key in ['metadata_sha256', 'counts_sha256', 'vocabulary_sha256',
                                'doc_ids_sha256', 'fit_mask_sha256', 'period_index_sha256']:
                        assert state[key] == corpus[key], 'Corpus changed: '+key
                    assert (runs/f'{tag}_parameters.npz').exists()
                    assert (runs/f'{tag}_outputs.npz').exists()
                    print('SKIP COMPLETE '+tag, flush=True)
                    continue
                raise RuntimeError('Existing incomplete run needs explicit review: '+tag)
            stream = (runs/f'{tag}.log').open('w')
            command = [sys.executable, str(Path(__file__).resolve()), '--root', str(ROOT), 'train',
                       '--mode', mode, '--k', str(k), '--seed', str(seed), '--epochs', '150',
                       '--warmstart', warm, '--tag', tag]
            proc = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            active.append((proc, stream, tag))
            print('START '+tag+' pid='+str(proc.pid), flush=True)
        time.sleep(2)
        remaining = []
        for proc, stream, tag in active:
            code = proc.poll()
            if code is None:
                remaining.append((proc, stream, tag))
            else:
                stream.close()
                print('EXIT '+tag+' '+str(code), flush=True)
                if code != 0:
                    raise RuntimeError('Training failed: '+tag)
        active = remaining
    cmd_quality([])

def check_gradients():
    r=np.random.default_rng(321);V,K,T=13,3,6
    x=r.poisson(.8,(14,V)).astype(float);times=np.array([0,0,1,1,2,2,3,3,4,4,5,5,5,5]);agg=np.array([x[times==t].mean(0) for t in range(T)]);agg/=agg.sum(1,keepdims=True)
    m=DETM(V,K,T,L=4,H=5,R=4,delta=.5,seed=18)
    m.zero_grad();f,diag=m.objective(x,times,agg,len(x),True,noise_seed=9);f.backward()
    errors={};h=1e-5
    for name,p in m.p.items():
     worst=0.
     for flat in r.choice(p.data.size,min(6,p.data.size),replace=False):
      idx=np.unravel_index(flat,p.data.shape);orig=p.data[idx];p.data[idx]=orig+h
      a=m.objective(x,times,agg,len(x),True,noise_seed=9)[0].data.item();p.data[idx]=orig-h
      b=m.objective(x,times,agg,len(x),True,noise_seed=9)[0].data.item();p.data[idx]=orig
      analytic=p.grad[idx];numeric=(a-b)/(2*h);err=abs(analytic-numeric)/(1+abs(analytic)+abs(numeric));worst=max(worst,err)
     errors[name]=worst
    assert max(errors.values())<1e-6,errors
    initial=float(m.objective(x,times,agg,len(x),False)[0].data)
    for e in range(80):
     m.zero_grad();loss,_=m.objective(x,times,agg,len(x),False);loss.backward();m.update(.01)
    final=float(m.objective(x,times,agg,len(x),False)[0].data)
    assert final<initial,(initial,final)
    a,b,eta=m.predict(x,times,agg);assert np.allclose(a.sum(1),1) and np.allclose(b.sum(-1),1)
    z=DETM(V,K,T,L=4,H=5,R=4,delta=.5,seed=18);u=DETM(V,K,T,L=4,H=5,R=4,delta=.5,seed=18)
    assert np.array_equal(z.objective(x,times,agg,len(x),True)[0].data,u.objective(x,times,agg,len(x),True)[0].data)
    out={'finite_difference_max_relative_error':max(errors.values()),'errors_by_parameter_block':errors,'toy_initial_deterministic_nelbo':initial,'toy_final_deterministic_nelbo':final,'probability_normalization':'passed','fixed_seed_reproducibility':'passed','architecture':'mean-field alpha; LSTM structured autoregressive eta; two-layer amortized theta; random-walk KL; embedding softmax decoder'}
    (ROOT/'model'/'gradient_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

def check_completion():
    r=np.random.default_rng(9);x=r.poisson(2,(14,19)).astype(float);times=r.integers(6,size=14);agg=np.full((6,19),1/19);m=DETM(19,4,T=6,L=6,H=7,R=5)
    scores,valid=completion(m,sparse.csr_matrix(x),times,agg)
    rng=np.random.default_rng(20261122);X=sparse.csr_matrix(x);observed=X.copy();observed.data=rng.binomial(X.data.astype(int),.5).astype(float);observed.eliminate_zeros();held=X-observed;theta,beta,_=m.predict(observed,times,agg)
    reference=np.array([-(held.getrow(i).toarray().ravel()*np.log(np.clip(theta[i]@beta[times[i]],1e-12,1))).sum()/held[i].sum() for i in range(14)])
    error=float(np.max(np.abs(reference-scores)));assert error<1e-12
    out={'dense_reference_max_absolute_error':error,'halves_seed':20261122,'valid_nonempty_halves':int(valid.sum()),'inference_input':'observed counts only','heldout_input':'scoring only','status':'passed'}
    (ROOT/'model'/'completion_check.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

def check_data_contract():
    with tempfile.TemporaryDirectory(prefix='contract_') as tmp:
        root=Path(tmp)
        saved_root=ROOT
        set_root(root)
        d=root/'data'
        d.mkdir()
        try:
            load_corpus('full')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Unfrozen corpus was accepted.')
        n=18
        table=pd.DataFrame({'doc_id':[f'd{i}' for i in range(n)],
            'treaty_id':[f't{i}' for i in range(n)],'family_id':[f'f{i}' for i in range(n)],
            'period':np.repeat(np.arange(6),3),'split':['train','validation','test']*6,
            'eligible_primary':[True]*17+[False],
            'eligible_benchmark':[True]*16+[False]*2})
        table.to_csv(d/'metadata.csv',index=False)
        x=sparse.csr_matrix(np.arange(n*7).reshape(n,7)%5)
        for name in ['counts_joint_full.npz','counts_benchmark.npz']:
            sparse.save_npz(d/name,x)
        for name in ['vocabulary_joint_full.json','vocabulary_benchmark.json']:
            (d/name).write_text(json.dumps([f'w{i}' for i in range(7)]))
        (d/'FINAL_FROZEN.json').write_text(json.dumps({'fixture':True}))
        df,X,times,eligible,fit,info=load_corpus('full')
        assert fit.sum()==17 and eligible.sum()==17 and info['n_periods']==6
        df,X,times,eligible,fit,info=load_corpus('benchmark')
        assert fit.sum()==6 and eligible.sum()==16
        assert np.array_equal(np.flatnonzero(fit),np.arange(0,18,3))
        agg=aggregate(X[fit],times[fit])
        reference=x[np.arange(0,18,3)].toarray().astype(float)
        reference/=reference.sum(1,keepdims=True)
        assert np.allclose(agg,reference)
        model=DETM(7,2,T=6,L=3,H=4,R=3)
        write_outputs(root/'fixture_outputs.npz',model,X,times,agg,df,eligible,fit,150)
        out=np.load(root/'fixture_outputs.npz')
        assert np.array_equal(out['doc_ids'],df.doc_id.to_numpy(str))
        assert np.array_equal(out['fit_mask'],fit)
        assert out['beta'].shape==(6,2,7) and out['theta'].shape==(18,2)

    set_root(saved_root)
    result={'status':'passed','six_period_fixture':True,'freeze_gate':'passed',
            'joint_and_benchmark_masks':'passed','training_only_period_aggregate':'passed',
            'aligned_outputs_and_normalization':'passed'}
    (saved_root/'model'/'data_contract_check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

def audit():
    rng = np.random.default_rng(801)
    V, K, T = 11, 3, 6
    m = DETM(V, K, T, L=4, H=5, R=4, delta=.3, seed=2)
    x = rng.poisson(1, (18, V)).astype(float)
    times = np.repeat(np.arange(T), 3)
    aggregate = rng.uniform(0, 1, (T, V))
    aggregate /= aggregate.sum(1, keepdims=True)
    checks = {}

    
    mu = rng.normal(size=(3, 4))
    lv = rng.normal(size=(3, 4))
    prior = rng.normal(size=(3, 4))
    var = .34
    expected = np.sum(.5 * (np.exp(lv) / var + (mu-prior)**2 / var
                           - 1 + np.log(var) - lv))
    observed = float(m.kl(Tensor(mu), Tensor(lv), Tensor(prior), var).data)
    assert abs(observed-expected) < 1e-12
    checks['analytical_gaussian_KL_absolute_error'] = abs(observed-expected)

    
    full = float(m.objective(x, times, aggregate, len(x), False)[0].data)
    weighted = sum(len(ix)/len(x) * float(m.objective(
        x[ix], times[ix], aggregate, len(x), False)[0].data)
        for ix in [np.arange(7), np.arange(7, len(x))])
    assert abs(full-weighted) < 1e-12
    checks['deterministic_minibatch_scaling_absolute_error'] = abs(full-weighted)

    
    p = {k: value.data for k, value in m.p.items()}
    h = np.zeros((1, m.R))
    c = h.copy()
    previous_eta = np.zeros((1, K))
    reference_eta = []
    for t in range(T):
        inp = aggregate[t:t+1] @ p['eta_map_W'] + p['eta_map_b']
        gates = inp @ p['lstm_Wx'] + h @ p['lstm_Wh'] + p['lstm_b']
        i, f, z, o = np.split(gates, 4, 1)
        c = expit(f)*c + expit(i)*np.tanh(z)
        h = expit(o)*np.tanh(c)
        previous_eta = (np.concatenate([h, previous_eta], 1)
                        @ p['eta_mu_W'] + p['eta_mu_b'])
        reference_eta.append(previous_eta.copy())
    eta, _, _, _ = m.globals(aggregate, False)
    error = float(np.max(np.abs(np.concatenate(reference_eta)-eta.data)))
    assert error < 1e-12
    checks['scipy_LSTM_autoregressive_eta_max_error'] = error

    
    theta, _ = m.theta(x/x.sum(1, keepdims=True), times, eta, False)
    beta = np.stack([softmax(p['alpha_mu'][t] @ p['rho'].T, axis=1)
                     for t in range(T)])
    reference_nll = -sum(np.dot(x[d], np.log(
        theta.data[d] @ beta[times[d]] + 1e-12))
        for d in range(len(x))) / len(x)
    diagnostics = m.objective(x, times, aggregate, len(x), False)[1]
    error = abs(reference_nll-diagnostics['nll'])
    assert error < 1e-12
    checks['manual_categorical_decoder_NLL_absolute_error'] = error

    
    old_rng_state = repr(m.rng.bit_generator.state)
    theta_a, beta_a, _ = m.predict(x, times, aggregate, batch=2)
    theta_b, beta_b, _ = m.predict(x, times, aggregate, batch=7)
    assert np.allclose(theta_a, theta_b, atol=1e-14)
    assert np.allclose(beta_a, beta_b, atol=1e-14)
    assert repr(m.rng.bit_generator.state) == old_rng_state
    checks['inference_batch_invariance'] = True
    checks['inference_preserves_rng_state'] = True

    
    parity = []
    gradient_error_by_block = {name: 0. for name in m.p}
    for noise_seed, subset in [(43, np.arange(len(x))),
                               (70, np.array([0, 1, 15, 16, 17]))]:
        xx, tt = x[subset].copy(), times[subset]
        xx[rng.random(xx.shape) < .55] = 0
        xx[:, 0] += 1
        m.zero_grad()
        dense_loss = m.objective(xx, tt, aggregate, len(x), True,
                                 noise_seed=noise_seed)[0]
        dense_value = float(dense_loss.data)
        dense_loss.backward()
        dense_gradients = {name: par.grad.copy() for name, par in m.p.items()}
        m.zero_grad()
        sparse_loss = m.objective(sparse.csr_matrix(xx), tt, aggregate,
                                  len(x), True, noise_seed=noise_seed)[0]
        sparse_value = float(sparse_loss.data)
        sparse_loss.backward()
        for name, par in m.p.items():
            gradient_error_by_block[name] = max(
                gradient_error_by_block[name],
                float(np.max(np.abs(par.grad-dense_gradients[name]))))
        assert abs(dense_value-sparse_value) < 1e-10
        parity.append(abs(dense_value-sparse_value))
    assert max(gradient_error_by_block.values()) < 1e-10
    sparse_theta, sparse_beta, _ = m.predict(
        sparse.csr_matrix(x), times, aggregate, batch=4)
    assert np.allclose(theta_a, sparse_theta, atol=1e-14)
    assert np.allclose(beta_a, sparse_beta, atol=1e-14)
    checks['dense_sparse_objective_max_error'] = max(parity)
    checks['dense_sparse_gradient_max_error_by_block'] = gradient_error_by_block
    checks['dense_sparse_inference_parity'] = True

    
    for parameter in m.p.values():
        parameter.requires_grad = False
    samples = np.array([float(m.globals(aggregate, True)[2].data)
                        for _ in range(2500)])
    qmu, qlv = p['alpha_mu'], p['alpha_lv']
    target = .5*np.sum(np.exp(qlv[0])+qmu[0]**2-1-qlv[0])
    for t in range(1, T):
        target += .5*np.sum((np.exp(qlv[t])+np.exp(qlv[t-1])
                            +(qmu[t]-qmu[t-1])**2)/m.delta
                            - 1 + np.log(m.delta)-qlv[t])
    standardized_error = ((samples.mean()-target)
                          / (samples.std(ddof=1)/np.sqrt(len(samples))))
    assert abs(standardized_error) < 4
    checks['alpha_RW_expected_KL'] = {
        'Monte_Carlo_samples': len(samples),
        'Monte_Carlo_mean': float(samples.mean()),
        'analytical_expectation': float(target),
        'standardized_error': float(standardized_error),
    }
    return checks

def check_audit():
    output = {
        'audit_date': '2026-11-22',
        'assessment': 'Mathematical and source-code audit; no blocking core bug found',
        'not_established': ['execution of original author PyTorch code',
                            'cross-runtime numerical equivalence',
                            'independent human domain validation',
                            'global optimization or convergence of full-corpus fits'],
        'primary_sources': [
            'https://github.com/adjidieng/DETM/blob/master/detm.py',
            'https://arxiv.org/html/1907.05545v2'],
        'source_comparison': {
            'q_alpha': 'time-factorized Gaussian with sampled predecessor in random-walk KL',
            'q_eta': 'LSTM features concatenated with preceding sampled prevalence state',
            'q_theta': 'two-layer document encoder conditional on period prevalence state',
            'decoder': 'softmax of topic/word embedding dot products',
            'objective_scaling': 'local minibatch averages plus global KL divided by corpus size; equivalent to original total objective divided by corpus size'},
        'configured_differences_requiring_disclosure': [
            'NumPy reverse-mode implementation rather than author PyTorch execution',
            'selected smaller network dimensions and one LSTM layer',
            'tanh activation, zero dropout, initialization and forget-gate bias',
            'jointly learned word embeddings; report any initialization or warm start',
            'shared configured transition variance for topic and prevalence states',
            'period aggregate normalized to vocabulary probability vector for LSTM input',
            'likelihood epsilon 1e-12 rather than author implementation 1e-6',
            'optimizer settings, clipping, training budget and any warm-up',
            'posterior-mean plug-in inference rather than integrated posterior prediction'],
        'checks': audit(),
        'audited_file_SHA256': {Path(__file__).name: sha256(__file__)},
    }
    path = ROOT/'model'/'audit_independent.json'
    path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))

def cmd_check(argv):
    check_gradients()
    check_completion()
    check_data_contract()
    check_audit()

COMMANDS = {'train': cmd_train, 'suite': cmd_suite, 'save-init': cmd_save_init,
            'evaluate': cmd_evaluate, 'quality': cmd_quality, 'seeds': cmd_seeds,
            'source-format': cmd_source_format, 'check': cmd_check}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=None, help='v3_0 data folder (read before anything else)')
    p.add_argument('command', choices=sorted(COMMANDS))
    p.add_argument('args', nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    COMMANDS[a.command](a.args)

if __name__ == '__main__':
    main()
