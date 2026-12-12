import hashlib
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import artifacts as a,banks


def test_lossless_array_materialization_exact_bytes_corruption_and_plain_fallback(tmp_path):
    x=np.tile(np.arange(128,dtype=np.float32),(512,1))
    plain=a.array(tmp_path,"plain.npy",x)
    packed=a.array(tmp_path,"packed.npy",x,compression="zlib")
    assert packed["encoding"]=="NPY_BYTESHUFFLE4_ZLIB/v1" and packed["decoded_sha256"]==plain["sha256"]
    assert packed["bytes"]<plain["bytes"]
    np.testing.assert_array_equal(a.load_array(tmp_path,packed),x)
    working=tmp_path/"node_local"
    restored=a.load_array(tmp_path,packed,working_root=working)
    assert isinstance(restored,np.memmap)
    np.testing.assert_array_equal(restored,x)
    assert a.load_array(tmp_path,packed,working_root=working).shape==x.shape
    path=working/(plain["sha256"]+".npy")
    with path.open("r+b") as handle: handle.seek(-1,2); handle.write(b"x")
    with pytest.raises(ValueError): a.load_array(tmp_path,packed,working_root=working)


def test_compressed_bank_external_raw_staging_matches_uncompressed_targets(tmp_path):
    n=270
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
    y=np.arange(n,dtype=np.int64)%6
    raw=np.random.default_rng(8).normal(size=(n,128)).astype(np.float32)
    parents={key:"a"*64 for key in ("source","population","checkpoint","selection","architecture","inputs")}
    def emit(lo,hi): return {"global":raw[lo:hi]}
    banks.build(tmp_path/"plain",bank="O",identities=ids,labels=y,parents=parents,export=emit,technical=True)
    scratch=tmp_path/"scratch_export"
    banks.build(tmp_path/"compressed",bank="O",identities=ids,labels=y,parents=parents,export=emit,technical=True,raw_root=scratch,compression="zlib")
    first=banks.Bank(tmp_path/"plain",bank="O",identities=ids,labels=y,parents=parents,technical=True)
    second=banks.Bank(tmp_path/"compressed",bank="O",identities=ids,labels=y,parents=parents,technical=True,working_root=tmp_path/"working")
    ix=np.array([0,269,128,1],np.int64)
    np.testing.assert_array_equal(first.gather(ix)["global"],second.gather(ix)["global"])
    assert first.manifest["ordered_ids_hash"]==second.manifest["ordered_ids_hash"]
    assert first.manifest["normalization"]==second.manifest["normalization"]
    assert not list(scratch.rglob("*.npy")) and not (tmp_path/"compressed/staging").exists()
