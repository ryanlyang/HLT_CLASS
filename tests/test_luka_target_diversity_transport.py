"""Transport references; CPU fixtures cannot satisfy four-CUDA acceptance."""
from pathlib import Path
import os
import pytest
import torch

from hlt_classification.luka_target_diversity_600k_hydra import transport,environment,contracts as c


@pytest.mark.parametrize('flag',[None,'0','true'])
def test_missing_or_wrong_transport_is_rejected_before_cuda(monkeypatch,flag):
    from hlt_classification.luka_target_diversity_600k_hydra import qualification
    if flag is None: monkeypatch.delenv('NCCL_P2P_DISABLE',raising=False)
    else: monkeypatch.setenv('NCCL_P2P_DISABLE',flag)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('Transport guard must precede CUDA queries'))
    with pytest.raises(PermissionError,match='NCCL_P2P_DISABLE'): qualification.allocation()


def test_inter_gpu_transfer_uses_host_in_both_copy_edges():
    class Tensor:
        device=torch.device('cuda:2')
        def __init__(self,device=None,events=None):
            self.device=self.device if device is None else torch.device(device)
            self.events=[] if events is None else events
        def to(self,device):
            self.events.append((str(self.device),str(device)))
            return Tensor(device,self.events)
    value=Tensor();result=transport.to_device(value,'cuda:0')
    assert result.events==[('cuda:2','cpu'),('cpu','cuda:0')]
    same=Tensor();transport.to_device(same,'cuda:2')
    assert same.events==[('cuda:2','cuda:2')]


def test_host_copy_reference_keeps_autograd_and_exact_bytes():
    x=torch.linspace(-2,3,17,requires_grad=True)
    y=transport.to_device(x,'cpu')
    (y.square().sum()).backward()
    torch.testing.assert_close(x.grad,2*x.detach(),rtol=0,atol=0)
    transport._exact(y,x.detach(),'same CPU bytes')
    with pytest.raises(ValueError,match='known-value mismatch'):
        transport._exact(torch.tensor([-0.]),torch.tensor([0.]),'signed zero')


@pytest.mark.parametrize('corrupt',[False,True])
def test_known_value_broadcast_reference_and_corruption_detection(monkeypatch,corrupt):
    from torch.nn.parallel import comm
    def broadcast(values,devices):
        output=[tuple(value.clone() for value in values) for device in devices]
        if corrupt: output[2][0][0]+=1
        return output
    monkeypatch.setattr(comm,'broadcast_coalesced',broadcast)
    if corrupt:
        with pytest.raises(ValueError,match='device2 tensor0'): transport._known_values([torch.device('cpu')]*4)
    else:
        value=transport._known_values([torch.device('cpu')]*4)
        assert value['passed'] and value['synthetic_only'] and not value['acceptance_eligible']
        assert len(value['devices'])==4 and all(item['device']=='cpu' for item in value['devices'])


def test_all_workers_pin_transport_before_python_and_override_inherited_value():
    root=Path(__file__).resolve().parents[1]
    for path in (root/'sbatch').glob('luka_target_diversity_600k_hydra_*.sh'):
        text=path.read_text(encoding='utf-8')
        assert text.index('export NCCL_P2P_DISABLE=1')<text.index('exec "$PYTHON"')
        assert '${NCCL_P2P_DISABLE' not in text
    runbook=(root/'docs/LUKA_TARGET_DIVERSITY_600K_HYDRA_RUNBOOK.md').read_text(encoding='utf-8')
    assert 'export NCCL_P2P_DISABLE=1' in runbook


def test_runtime_fingerprint_records_transport_setting(monkeypatch):
    monkeypatch.setenv('NCCL_P2P_DISABLE','1')
    value=environment.capture(source_hash='a'*64,technical=True)
    assert value['contract'].endswith('_ENVIRONMENT/v3') and value['transport_environment']==transport.ENVIRONMENT
    monkeypatch.setenv('NCCL_P2P_DISABLE','0')
    with pytest.raises(environment.RuntimeDriftError) as error:
        environment.verify(value,source_hash='a'*64,technical=True)
    assert any(row['path']=='/transport_environment/NCCL_P2P_DISABLE' for row in error.value.changes)


def test_pascal_manual_attention_mechanics_on_cpu(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import qualification,training
    original=training.new_model; previous=torch.are_deterministic_algorithms_enabled()
    def native_pascal(task):
        net=original(task)
        for module in net.modules():
            if hasattr(module,'use_sdpa'): module.use_sdpa=False
        return net
    monkeypatch.setattr(training,'new_model',native_pascal)
    try:
        torch.use_deterministic_algorithms(True)
        result=qualification.mechanics(tmp_path,source_hash='a'*64,environment_hash='b'*64,device='cpu')
        assert result['passed'] and result['mechanical_updates']==2 and not result['particle_reads']
    finally: torch.use_deterministic_algorithms(previous)
