"""Registered stable CONCAT memory/input-gradient execution."""
def model_options(spec,stage):
    return dict(pair_storage=stage=="CONCAT",pointwise_dgrad=stage=="CONCAT")
