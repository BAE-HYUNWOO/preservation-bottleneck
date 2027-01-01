def summarize(a,cols=('role','method')):
    b=a.groupby(list(cols)).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum'),interventions=('intervention','sum')).reset_index()
    b['net']=b.repair-b.harm
    return b
