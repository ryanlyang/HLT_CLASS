"""The reference DE000 graph/objective, with no scientific reimplementation."""
from hlt_classification.luka_sixclass_wide_b256_oscar.model import (
    objective, main_loss, forward, installed_parity, model_config, model_contract,
    NativeParticleTransformer, classifier, new_model as original_new_model)


def new_model(stage, *, pair_storage=False, pointwise_dgrad=False):
    if stage != 'DE000' or pair_storage or pointwise_dgrad:
        raise PermissionError('This experiment only constructs native DE000')
    return original_new_model(stage)
