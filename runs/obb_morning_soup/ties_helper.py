"""TIES-Merging and task arithmetic helpers operating on state_dicts (float32)."""
import torch

def task_arithmetic(sds, base_sd, weights, base_ref=None):
    """Return base_ref*(1 - sum w*(1-scale)) ... general form: ref + sum weights[i]*(sds[i]-base_sd)."""
    if base_ref is None:
        base_ref = base_sd
    out = {}
    for k in base_sd:
        if base_sd[k].is_floating_point():
            acc = base_ref[k].clone()
            for sd, w in zip(sds, weights):
                if abs(w) > 0:
                    acc.add_(sd[k] - base_sd[k], alpha=w)
            out[k] = acc
        else:
            out[k] = sds[0][k]
    return out

def ties_merge(sds, base_sd, density=0.5, scale=1.0, model_weights=None):
    """Trim -> Elect Sign -> Disjoint Merge on task vectors (sds[i] - base_sd)."""
    n = len(sds)
    if model_weights is None:
        model_weights = [1.0] * n
    out = {}
    for k in base_sd:
        b = base_sd[k]
        if not b.is_floating_point():
            out[k] = sds[0][k]
            continue
        deltas = torch.stack([sd[k] - b for sd in sds])  # (n, ...)
        if density < 1.0:
            flat = deltas.reshape(n, -1)
            kth = max(1, int(flat.shape[1] * (1 - density)))
            # threshold per model at top density magnitudes
            thresh = flat.abs().kthvalue(kth, dim=1, keepdim=True).values
            mask = (deltas.abs().reshape(n, -1) >= thresh).reshape_as(deltas)
            deltas = torch.where(mask, deltas, torch.zeros_like(deltas))
        # elect sign by sum of magnitude weighted by model_weights
        mw = torch.tensor(model_weights, dtype=deltas.dtype).view((n,) + (1,) * (deltas.dim() - 1))
        mass = (deltas * mw).sum(dim=0)
        elect = torch.sign(mass)
        # disjoint merge: mean of values whose sign == elect (and non-zero)
        pos = (torch.sign(deltas) == elect.unsqueeze(0)) & (elect.unsqueeze(0) != 0) & (deltas != 0)
        vals = torch.where(pos, deltas, torch.zeros_like(deltas))
        cnt = pos.sum(dim=0).clamp(min=1)
        merged_delta = vals.sum(dim=0) / cnt
        out[k] = b + scale * merged_delta
    return out
