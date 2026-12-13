"""Pinned Hydra transport: no NCCL P2P and no direct inter-GPU .to copies."""
import hashlib
import os

ENVIRONMENT={"NCCL_P2P_DISABLE":"1"}


def require_environment():
    if any(os.environ.get(name)!=value for name,value in ENVIRONMENT.items()):
        raise PermissionError("Hydra transport requires NCCL_P2P_DISABLE=1 before Python/CUDA initialization")


def to_device(value,device):
    import torch
    device=torch.device(device)
    if value.device.type=="cuda" and device.type=="cuda" and value.device!=device:
        # NCCL_P2P_DISABLE does not govern Tensor.to peer copies. Stage through
        # host memory explicitly; both CopyBackward edges preserve autograd.
        return value.to("cpu").to(device)
    return value.to(device)


def _exact(actual,expected,label):
    import torch
    actual=actual.detach().cpu().contiguous(); expected=expected.contiguous()
    if actual.shape!=expected.shape or actual.dtype!=expected.dtype or not torch.equal(actual.view(torch.uint8),expected.view(torch.uint8)):
        raise ValueError(f"GPU transport known-value mismatch: {label}; expected_first={expected.flatten()[:8].tolist()}, observed_first={actual.flatten()[:8].tolist()}")
    return hashlib.sha256(actual.numpy().tobytes()).hexdigest()


def verify_known_values():
    """Synthetic byte checks, not real-data/model/resource acceptance."""
    import torch
    from torch.nn.parallel.comm import broadcast_coalesced
    require_environment()
    if torch.cuda.device_count()!=4: raise PermissionError("Transport check requires four CUDA devices")
    return _known_values([torch.device("cuda",index) for index in range(4)])


def _known_values(devices):
    import torch
    from torch.nn.parallel.comm import broadcast_coalesced
    sizes=(8,257,65537,1048583,1048577,1048601)
    expected=[(((torch.arange(size,dtype=torch.int64)*37+index)%8191-4095).float()/16) for index,size in enumerate(sizes)]
    expected += [torch.arange(259,dtype=torch.int64)*101-77,torch.arange(263)%3==1]
    source=[value.to(devices[0]) for value in expected]
    copied=broadcast_coalesced(source,devices)
    records=[]
    for rank,values in enumerate(copied):
        hashes=[_exact(value,reference,f"broadcast device{rank} tensor{index}") for index,(value,reference) in enumerate(zip(values,expected))]
        if len(values)!=len(expected): raise ValueError("GPU transport tensor inventory differs")
        _exact(to_device(values[2],devices[0]),expected[2],f"host-stage device{rank} to master")
        records.append(dict(index=rank,device=str(devices[rank]),tensor_sha256=hashes))
    leaves=[(torch.arange(17,device=device,dtype=torch.float32)+rank).requires_grad_() for rank,device in enumerate(devices)]
    loss=sum((rank+1)*to_device(value,devices[0]).sum() for rank,value in enumerate(leaves))
    loss.backward()
    for rank,value in enumerate(leaves):
        _exact(value.grad,torch.full((17,),rank+1,dtype=torch.float32),f"autograd device{rank}")
    return dict(passed=True,check="synthetic_transport_bytes_and_host_copy_autograd",environment=dict(ENVIRONMENT),
        devices=records,point_to_point="host_staged",synthetic_only=True,particle_reads=False,acceptance_eligible=False)
