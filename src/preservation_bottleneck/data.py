"""Portable access to the optional local activation bank."""
import pandas as pd
from .paths import LOCAL

def load_hidden_registry():
    r=pd.read_csv(LOCAL/"activations"/"registry.csv")
    assert len(r)==7200 and not r.duplicated(["model","id"]).any()
    r["path"] = r.model.map(lambda m: str(LOCAL/"activations"/f"{m}.h5"))
    assert not r.duplicated(["path","row"]).any()
    return r
