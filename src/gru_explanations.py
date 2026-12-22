"""Hold the GRU fixed. Explain the mean of three probabilities on unseen families."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

from src.boost_analysis import column_groups, row_loss
from src.interpret_gru import OUT, JOBS, recover
from src.logistic import preprocessor
from src.sequences import CHANNELS, FEATURES, KEY, KINDS, ROLES, STREETS, load

STAGES = tuple(STREETS.values())
REPEATS = 5
TOL = .001


def valid_mask(events, lengths):
    return torch.arange(events.size(1))[None, :] < lengths[:, None]


def ensemble(models, x, events, lengths):
    return torch.stack([m(x, events, lengths).sigmoid() for m in models]).mean(0)


@torch.no_grad()
def predict(models, x, events, lengths):
    """Support genuine empty histories by using the GRU's zero initial state."""
    out = torch.empty(len(x))
    for i in range(0, len(x), 512):
        j = slice(i, i+512)
        k = lengths[j]
        p = ensemble(models, x[j], events[j], k.clamp_min(1))
        empty = k.eq(0)
        if empty.any():
            tab = x[j][empty]
            probs = []
            for model in models:
                zero = tab.new_zeros(len(tab), model.gru.hidden_size)
                both = torch.cat([model.context(tab), zero], dim=1)
                probs.append(model.head(both).squeeze(-1).sigmoid())
            p[empty] = torch.stack(probs).mean(0)
        out[j] = p
    return out


def remove(events, lengths, drop):
    """Compact retained events in order. Padding never becomes an event."""
    keep = valid_mask(events, lengths) & ~drop
    n = keep.sum(1)
    result = torch.zeros_like(events)
    result[valid_mask(events, n)] = events[keep]
    return result, n


def reference(train, hold):
    """Use the fitting rows' snapshot mean and mean real token, at fixed length."""
    tab = train.x.mean(0).expand_as(hold.x)
    mean = train.events[valid_mask(train.events, train.lengths)].mean(0)
    return tab, mean * valid_mask(hold.events, hold.lengths).unsqueeze(2)


def groups(train_rows, target, width):
    features = FEATURES[target]
    prep = preprocessor(features).fit(train_rows[features])
    tab = column_groups(prep.get_feature_names_out())
    tab["positions"] = tab.pop("actor") + tab.pop("bettor")
    if "paired_board" in tab:
        tab["board_texture"] = tab.pop("paired_board") + tab.pop("max_suit_count")
    seq = {"action": KINDS, "role": ROLES, "event_street": STAGES,
           "prior_pot": ["log_pot_bb"], "sizing": ["log_paid_bb","log_call_bb","wager_fraction"],
           "players_left": ["active_before"]}
    seq = {g: [CHANNELS.index(n) for n in names] for g,names in seq.items()}
    for mapping, size in [(tab, width), (seq, len(CHANNELS))]:
        if sorted(j for cols in mapping.values() for j in cols) != list(range(size)):
            raise ValueError("Groups must partition all encoded columns")
    return tab, seq


def integrated_gradients(models, x, events, lengths, x0, e0, steps):
    """Midpoint integration along a straight line, differentiating probability."""
    ax, ae = torch.zeros_like(x), torch.zeros_like(events)
    # Average each model's gradient before multiplying by its input displacement.
    chunk = max(1, min(32, 1024 // steps))
    for i in range(0, len(x), chunk):
        j = slice(i, i+chunk)
        dx = x[j]-x0[j]
        de = events[j]-e0[j]
        for start in range(0, steps, 64):
            a = (torch.arange(start, min(steps, start+64)) + .5) / steps
            xx = (x0[j] + a[:,None,None]*dx).flatten(0,1).requires_grad_()
            ee = (e0[j] + a[:,None,None,None]*de).flatten(0,1).requires_grad_()
            ll = lengths[j].repeat(len(a))
            for model in models:
                p = model(xx, ee, ll).sigmoid()
                gx, ge = torch.autograd.grad(p.sum(), (xx,ee))
                ax[j] += gx.view(len(a), *dx.shape).sum(0)
                ae[j] += ge.view(len(a), *de.shape).sum(0)
    count = steps * len(models)
    return ax*(x-x0)/count, ae*(events-e0)/count


def attribute(models, hold, x0, e0, p):
    """Increase integration resolution for rows with a large completeness residual."""
    x, e, n = hold.x, hold.events, hold.lengths
    base = predict(models, x0, e0, n)
    tx, te = torch.zeros_like(x), torch.zeros_like(e)
    used = torch.zeros_like(n)
    ids = torch.arange(len(n))
    for steps in (32, 128, 512, 2048):
        if not len(ids):
            break
        tx[ids], te[ids] = integrated_gradients(models, x[ids], e[ids], n[ids], x0[ids], e0[ids], steps)
        used[ids] = steps
        error = p - base - tx.sum(1) - te.sum((1,2))
        ids = torch.where(error.abs() > TOL)[0]
    if not torch.isfinite(error).all() or (error.abs() > TOL).any():
        raise ValueError(f"Check integration, maximum residual {error.abs().max().item()}")
    return tx, te, base, used, error


def permutations(lengths, repeats, seed):
    """Common shuffles across groups, always within the same outer fold."""
    rng = np.random.default_rng(seed)
    blocks = [torch.where(lengths.eq(n))[0].numpy() for n in lengths.unique()]
    for _ in range(repeats):
        tab = rng.permutation(len(lengths))
        seq = np.empty_like(tab)
        for group in blocks:
            seq[group] = rng.permutation(group)
        yield tab, seq


def matched_roles(models, hold, p, fold, exact=True):
    """Keep street boundaries and dealer events fixed. Optionally match all actions."""
    x, e, n = hold.x, hold.events, hold.lengths
    cols = [CHANNELS.index(s) for s in ROLES]
    kinds = KINDS if exact else ("board",)
    signature = e[:, :, [CHANNELS.index(s) for s in (*kinds, *STAGES)]]
    labels = np.unique(signature.numpy().reshape(len(e), -1), axis=0, return_inverse=True)[1].reshape(-1)
    groups = pd.Series(labels).groupby(labels).indices
    alternatives = torch.zeros(len(n), dtype=torch.bool)
    blocks = []
    for group in groups.values():
        if len(group) > 1:
            values = e[group][:,:,cols]
            if not torch.equal(values, values[:1].expand_as(values)):
                blocks.append(group)
                alternatives[group] = True
    rng = np.random.default_rng(501+fold)
    losses, changed = [], []
    for _ in range(REPEATS):
        order = np.arange(len(x))
        for group in blocks:
            order[group] = rng.permutation(group)
        modified = e.clone()
        modified[:,:,cols] = e[order][:,:,cols]
        changed.append(modified.ne(e).any(2).any(1).numpy())
        losses.append(row_loss(hold.y.numpy(), predict(models,x,modified,n).numpy()))
    return pd.DataFrame(dict(role_alternative=alternatives.numpy(),
        changed_fraction=np.mean(changed, axis=0),
        matched_role_loss=np.mean(losses, axis=0)-row_loss(hold.y.numpy(), p.numpy())))


def feature_effects(models, hold, maps, attributions, baselines, p, fold):
    x, e, n = hold.x, hold.events, hold.lengths
    y = hold.y.numpy()
    original = row_loss(y, p.numpy())
    draws = list(permutations(n, REPEATS, 42+fold))
    output = {}
    for k, (parts, data, ig, baseline) in enumerate(zip(maps, (x,e), attributions, baselines)):
        for name, cols in parts.items():
            def score(replacement):
                changed = data.clone()
                changed[...,cols] = replacement
                return predict(models, x if k else changed, changed if k else e, n).numpy()
            permuted = np.stack([score(data[...,cols][order[k]]) for order in draws])
            masked = score(baseline[...,cols])
            # Average losses, not predictions, across the independent randomizations.
            output[f"perm_{name}"] = (row_loss(y,permuted)-original).mean(0)
            output[f"mask_{name}"] = row_loss(y,masked)-original
            output[f"ig_{name}"] = ig[...,cols].flatten(1).sum(1).numpy()
    return pd.DataFrame(output)


def ablate(models, hold, p, event_ig):
    x, e, n = hold.x, hold.events, hold.lengths
    valid = valid_mask(e,n)
    out = {}
    for name in (*KINDS, *STAGES, "all"):
        dropped = valid if name == "all" else valid & e[:,:,CHANNELS.index(name)].eq(1)
        effect = torch.where(dropped.any(1))[0]
        q = torch.full_like(p, torch.nan)
        if len(effect):
            compact, count = remove(e[effect], n[effect], dropped[effect])
            q[effect] = predict(models, x[effect], compact, count)
        out[name] = q.numpy()
    # Score each valid single-token deletion exactly once.
    r, pos = torch.where(valid)
    reduced = torch.empty(len(r))
    for start in range(0,len(r),512):
        j = slice(start,start+512)
        idx = r[j]
        dropped = torch.zeros_like(valid[idx])
        dropped[torch.arange(len(idx)),pos[j]] = True
        compact, count = remove(e[idx],n[idx],dropped)
        reduced[j] = predict(models,x[idx],compact,count)
    tokens = e[valid]
    def decode(names):
        return np.asarray(names)[tokens[:,[CHANNELS.index(s) for s in names]].argmax(1).numpy()]
    info = pd.DataFrame(dict(position=pos.numpy()+1, remaining=(n[r]-pos-1).numpy(),
                             kind=decode(KINDS), role=decode(ROLES), event_street=decode(STAGES),
                             wager_fraction_z=tokens[:,CHANNELS.index("wager_fraction")].numpy(),
                             without=reduced.numpy(), ig=event_ig.sum(2)[valid].numpy()))
    return pd.DataFrame(out), info, r.numpy()


def explain_job(job):
    target, fold = job
    rows, train, hold, fit_ids, ids, models, checks = recover(target, fold)
    maps = groups(rows.iloc[fit_ids],target,hold.x.shape[1])
    x0,e0 = reference(train, hold)
    p = predict(models,hold.x,hold.events,hold.lengths)
    tx,te,base,steps,error = attribute(models,hold,x0,e0,p)
    print(target,fold,"integrated",float(error.abs().max()),flush=True)
    effects = feature_effects(models,hold,maps,(tx,te),(x0,e0),p,fold)
    matched = pd.concat([matched_roles(models,hold,p,fold,exact).add_prefix(prefix)
                         for exact,prefix in [(True,"exact_"), (False,"street_")]], axis=1)
    removed, events, index = ablate(models,hold,p,te)
    _, raw = load(target)
    events["wager_fraction"] = np.concatenate([raw[i][:,CHANNELS.index("wager_fraction")] for i in ids])
    keys = rows.iloc[ids][KEY+["family","fold","street","length",target]].reset_index(drop=True)
    summary = keys.assign(probability=p.numpy(), reference=base.numpy(), steps=steps.numpy(),
                          residual=error.numpy())
    name = f"{target}_{fold}.csv.gz"
    pd.concat([summary, effects, matched, removed.add_prefix("omit_")],axis=1).to_csv(
        OUT / f"effects_{name}", index=False)
    pd.concat([keys.iloc[index][KEY].reset_index(drop=True),events],axis=1).to_csv(
        OUT / f"events_{name}", index=False)
    print(target,fold,"complete",len(keys),len(events),flush=True)
    return checks


def run(workers=5):
    OUT.mkdir(exist_ok=True, parents=True)
    if workers == 1:
        checks = list(map(explain_job,JOBS))
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            checks = list(pool.map(explain_job, JOBS))
    pd.concat(checks).to_csv(OUT / "verification.csv",index=False)


if __name__ == "__main__":
    run()
