import torch
import pytest
from gocube_golden.board_spec import BoardSpec
from gocube_golden.model_factory import new_model, model_metadata, load_model, shared_board_model, inference_board_model
from gocube_golden.torus9_m137_5ch import RESTNET_ARCHITECTURE_ID

def test_restnet_mixed_transfer_and_checkpoint():
    torch.set_num_threads(1)
    board = BoardSpec(9,9,1.5)
    model = new_model(hidden=256, blocks=6, board=board, architecture_id=RESTNET_ARCHITECTURE_ID)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    view = shared_board_model(model, BoardSpec(16,16,5.5))
    assert view.embed_bn.running_mean is model.embed_bn.running_mean
    x=torch.rand(2,5,256); x[:,2]=1
    view.train()
    out=view.forward_training(x)
    sum(t.square().mean() for t in out).backward()
    opt.step()
    assert model.embed_bn.num_batches_tracked.item()==1
    model.eval()
    raw={"metadata":model_metadata(model),"model_state_dict":model.state_dict()}
    loaded=load_model(raw)
    for n in (9,13,16,19):
        m=inference_board_model(loaded, BoardSpec(n,n,5.5))
        x=torch.rand(2,5,n*n);x[:,2]=1
        a,b=m(x)
        assert a.shape==(2,n*n+1) and b.shape==(2,3)
        assert torch.equal(m.embed_bn.running_mean,model.embed_bn.running_mean)
        shifted=x.reshape(2,5,n,n).roll((2,3),(-2,-1)).reshape_as(x)
        aa,bb=m(shifted)
        torch.testing.assert_close(aa[:,:-1],a[:,:-1].reshape(2,n,n).roll((2,3),(-2,-1)).reshape(2,-1),rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(aa[:,-1],a[:,-1],rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(bb,b,rtol=1e-4,atol=2e-5)
