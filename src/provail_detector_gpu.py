"""GPU screening backend; dual Newton logistic with CPU fallback on numerical failure."""
import numpy as np
import torch
import threading

_SOLVE_LOCK = threading.Lock()

def _solve(a, b):
    with _SOLVE_LOCK:
        return torch.linalg.solve(a, b)

def _recoverable(exc):
    return isinstance(exc, (torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError)) or "lazy wrapper should be called at most once" in str(exc)

def lr_many(x,y,keys,cpu_fit,device='cuda',log=None):
    log=log or (lambda msg: None)
    # Liblinear regularizes the synthetic intercept feature as well.
    out={}; keys=list(keys)
    def batch(ks):
        a=torch.as_tensor(np.stack([x[:,p,:] for p,c in ks]),device=device,dtype=torch.float32)
        scale=a.square().mean((1,2)).sqrt().clamp_min(1e-12)
        a=a/scale[:,None,None]; a=torch.cat((a,torch.ones_like(a[:,:,:1])),2)
        yy=torch.as_tensor(y*2-1,device=device,dtype=a.dtype); z=a*yy[None,:,None]
        K=z@z.transpose(1,2); C=torch.tensor([float(c) for p,c in ks],device=device)[:,None]
        u=(C*.5).expand(-1,len(y)).clone()
        def objective(v):
            t=(v/C).clamp(1e-7,1-1e-7)
            return .5*(v*(K@v.unsqueeze(-1)).squeeze(-1)).sum(1)+(C*(t*t.log()+(1-t)*(1-t).log())).sum(1)
        for _ in range(60):
            t=(u/C).clamp(1e-7,1-1e-7); g=(K@u.unsqueeze(-1)).squeeze(-1)+torch.logit(t)
            H=K+torch.diag_embed(1/(C*t*(1-t)))
            step=_solve(H,g.unsqueeze(-1)).squeeze(-1)
            old=objective(u); rate=torch.ones_like(C)
            for _ in range(25):
                v=(u-rate*step).clamp(min=1e-7); v=torch.minimum(v,C*(1-1e-7)); good=objective(v)<=old+1e-6
                if bool(good.all()): break
                rate=torch.where(good[:,None],rate,rate*.5)
            u=v
            if float(g.abs().max())<1e-4: break
        w=(z.transpose(1,2)@u.unsqueeze(-1)).squeeze(-1)
        # Primal stationarity check, relative to regularized weight norm.
        grad=w-(z.transpose(1,2)@(C*torch.sigmoid(-(z@w.unsqueeze(-1)).squeeze(-1))).unsqueeze(-1)).squeeze(-1)
        err=grad.norm(dim=1)/w.norm(dim=1).clamp_min(1e-8)
        ww=(w[:,:-1]/scale[:,None]).cpu().numpy(); bb=w[:,-1].cpu().numpy(); ee=err.cpu().numpy()
        for i,(p,c) in enumerate(ks):
            if not np.isfinite(ee[i]) or ee[i]>2e-3: out[p,c]=cpu_fit(x[:,p,:],y,c)
            else:
                s=x[:,p,:]@ww[i]+bb[i]; out[p,c]=(ww[i].astype('float64'),float(bb[i]),float(s.mean()),max(float(s.std()),1e-12))
    size=4; i=0
    while i<len(keys):
        try:
            ks=keys[i:i+size]; log(f"LR GPU BATCH START size={len(ks)}")
            batch(ks); i+=size; log(f"LR GPU BATCH DONE {min(i,len(keys))}/{len(keys)}"); size=min(16,size*2)
        except RuntimeError as exc:
            if not _recoverable(exc): raise
            if "lazy wrapper" in str(exc):
                log(f"LR GPU RETRY CPU fallback size={len(ks)}: {exc}")
                for p,c in ks: out[p,c]=cpu_fit(x[:,p,:],y,c)
                i+=len(ks)
                continue
            torch.cuda.empty_cache()
            log(f"LR GPU RETRY size={size}")
            if size==1:
                p,c=keys[i]; out[p,c]=cpu_fit(x[:,p,:],y,c); i+=1
            else: size=max(1,size//2)
    return out

def lda_many(x,y,regs,cpu_fit,device='cuda'):
    try:
        a=torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32); yy=torch.as_tensor(y,device=device)
        m0=a[yy==0].mean(0); m1=a[yy==1].mean(0); d=m1-m0
        z=(a-torch.where(yy[:,None]==1,m1,m0))/len(y)**.5
        G=z@z.T; zd=z@d; dim=a.shape[1]; mu=float(G.trace()/dim); ms=float(G.square().sum()/dim**2)
        den=(len(y)+1)*(ms-mu*mu/dim); oas=1. if den<=0 else min(1.,max(1e-6,(ms+mu*mu)/den)); out={}
        for reg in regs:
            r=oas if reg=='OAS' else float(reg); lam=r*mu; k=(1-r)/lam
            M=G*k; M.diagonal().add_(1); w=(d-k*(z.T@_solve(M,zd)))/lam
            residual=((1-r)*(z.T@(z@w))+lam*w-d).norm()/d.norm().clamp_min(1e-12)
            if not torch.isfinite(residual) or float(residual)>1e-4: return cpu_fit(x,y,regs)
            b=float(-.5*(m1+m0)@w)+float(np.log((y==1).sum()/(y==0).sum())); out[reg]=(w.cpu().numpy().astype('float64'),b,r)
        return out
    except RuntimeError as exc:
        if not _recoverable(exc): raise
        torch.cuda.empty_cache(); return cpu_fit(x,y,regs)
