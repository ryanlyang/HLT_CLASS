"""One CONCAT optimization trajectory across two allocations, including retries."""
from . import contracts as c

CUT = 8
FIRST = 'CONCAT_first'
KEY = 'CONCAT'


def boundary(journal):
    """The epoch hash includes the state reference and the entire prefix."""
    c.require(journal.cfg['epochs']==15 and len(journal.chain)>=CUT,
              'Missing CONCAT epoch 8 boundary')
    row = journal.chain[CUT-1]
    return c.record('CONCAT_BOUNDARY',journal.scope,journal.source,
                    dict(journal.parents,epoch=row['content_hash']),id=KEY,
                    update=CUT*journal.steps,epoch=CUT,epochs=15,
                    states=[x['data']['state'] for x in journal.chain[CUT-2:CUT]])


def check(journal,expected):
    c.require(c.encode(boundary(journal))==c.encode(expected),'Changed CONCAT boundary')


def train(model,train_set,val,base,journal,devices,segment,guard):
    from . import training
    c.require(model.spec.name==KEY and not base and journal.cfg['epochs']==15,
              'Only a full CONCAT fit can be segmented')
    n = len(journal.scan(train_set))
    if segment==FIRST:
        c.require(n<=CUT and not any((journal.path/name).exists() for name in
                  ('selected.json','fit.json','bank.json','validation.npz','selected.pt','bank.npz')),
                  'Advanced or published CONCAT prefix')
        if n<CUT:
            training.train(model,train_set,val,base,journal,devices,stop_after=CUT,before_commit=guard)
        c.require(len(journal.chain)==CUT,'CONCAT overran the boundary')
        for i,row in enumerate(journal.chain[-2:],CUT-1):
            c.verify(journal.live,row['data']['state'],f'epoch-{i:02d}.pt')
        return boundary(journal)
    check(journal,segment)
    # Journal.recover authenticates the last two live generations. Never restart
    # from scratch, including on a retry after the prefix states have retired.
    return training.train(model,train_set,val,base,journal,devices,before_commit=guard)


def verify(run,expected):
    binding = c.read(run.folder(KEY)/'parents.json','PARENTS',run.scope,run.source)
    c.require(binding['parents']=={'spec':run.lock} and binding['data']['id']==KEY,
              'Wrong CONCAT lineage')
    journal = run.journal(KEY,dict(binding=binding['content_hash']))
    journal.scan(run.pop.indices['train'],getattr(run,'_samples',None))
    check(journal,expected)
