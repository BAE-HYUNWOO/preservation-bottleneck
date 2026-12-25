import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from scipy.special import logit
class Gate:
 def __init__(self,scaler,pca,model,cal=None,mode='None'):
  self.scaler,self.pca,self.model,self.cal,self.mode=scaler,pca,model,cal,mode
 def predict(self,x):
  x=self.scaler.transform(x);x=self.pca.transform(x) if self.pca is not None else x
  p=self.model.predict_proba(x)[:,1]
  if self.mode=='Platt':p=self.cal.predict_proba(logit(np.clip(p,1e-6,1-1e-6))[:,None])[:,1]
  if self.mode=='Isotonic':p=self.cal.predict(p)
  return p
def fit_gate(x,y,kind,dim):
 sc=StandardScaler().fit(x);x=sc.transform(x);pc=PCA(n_components=min(dim,len(x)-1,x.shape[1]),svd_solver='randomized',random_state=70).fit(x) if dim else None;x=pc.transform(x) if pc is not None else x
 m=LogisticRegression(C=.01,max_iter=500) if kind=='Logistic' else MLPClassifier(hidden_layer_sizes=(64,),alpha=1,max_iter=150,random_state=70)
 return Gate(sc,pc,m.fit(x,y))
def calibrate(p,y,mode):
 if mode=='Platt':return LogisticRegression(C=1,max_iter=500).fit(logit(np.clip(p,1e-6,1-1e-6))[:,None],y)
 if mode=='Isotonic':return IsotonicRegression(out_of_bounds='clip').fit(p,y)
 return None
