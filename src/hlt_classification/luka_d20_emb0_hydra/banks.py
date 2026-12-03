"""Teacher banks are forbidden in the EMB0 follow-up."""
class Bank:
    def __init__(self,*args,**kwargs):
        raise PermissionError('EMB0 has no teacher or embedding target bank')

def export(*args,**kwargs):
    raise PermissionError('EMB0 cannot export a teacher bank')
