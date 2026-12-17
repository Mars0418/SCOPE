"""Explicit phase boundary and cache provenance; no automatic training submission."""
import hashlib
import torch
from .loss import direction_pretrain_loss, joint_loss

def person_sha256(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.person.state_dict().items()):
        a=tensor.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()

def freeze_direction(model):
    model.freeze_initial()
    for p in model.person.parameters():
        p.grad=None
    return dict(person_state_sha256=person_sha256(model),coordinate_axes="dataset",
                coordinate_unit="cm",stage="frozen_initial_direction")

def direction_step(model,c,labels,optimizer):
    if not any(p.requires_grad for p in model.person.parameters()):
        raise ValueError("Initial encoder is frozen")
    model.train();optimizer.zero_grad(set_to_none=True)
    _,d=model.predict_initial(c)
    value,n=direction_pretrain_loss(d,labels,c["eye_xyz_cm"].float())
    if not torch.isfinite(value):raise RuntimeError("Nonfinite direction loss")
    if n:
        value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.person.parameters()):
            raise RuntimeError("Nonfinite initial-direction gradient")
        optimizer.step()
    return dict(loss=float(value.detach()),supervised_samples=n)

def validate_prepared_batch(model,c,receipt):
    if receipt.get("status") != "ready":
        raise ValueError("Candidate receipt is not ready (R5 candidate generation is incomplete)")
    if receipt.get("sampler") != "R5":
        raise ValueError("Candidate receipt must identify the R5 sampler")
    if receipt.get("coordinate_axes")!="dataset" or receipt.get("coordinate_unit")!="cm":
        raise ValueError("Coordinate contract mismatch")
    if any(p.requires_grad for p in model.person.parameters()):
        raise ValueError("Freeze initial encoder before training on cached candidates")
    if receipt.get("person_state_sha256") != person_sha256(model):
        raise ValueError("Candidate receipt belongs to a different initial encoder")
    if "proposal_direction_world" not in c:
        raise ValueError("Candidate batch lacks its proposal directions")

def refinement_step(model,c,labels,optimizer,receipt,loss_config=None):
    validate_prepared_batch(model,c,receipt)
    model.train();optimizer.zero_grad(set_to_none=True)
    out=model(c)
    value,detail=joint_loss(out,labels,c,loss_config)
    if not torch.isfinite(value):raise RuntimeError("Nonfinite refinement loss")
    if detail["supervised_samples"]:
        value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite refinement gradient")
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.,error_if_nonfinite=True)
        optimizer.step()
    # Selection/epoch aggregation must use detail['total'], with all terms included.
    return out,detail
