"""Compatibility bridge; legacy GPU implementation retained until GPU parity."""
def generate(engine,batch,records,edits):
    from ..provail_final_intervention import heterogeneous
    return heterogeneous(engine,batch,records,edits)
