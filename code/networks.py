"""Synthetic instances and the exact coverage expansion."""
import random,itertools,time
from dataclasses import replace
import numpy as np
from model import NetworkInstance
def _freeze(values):
    return tuple(tuple(int(x) for x in row) for row in values)

def large_layered(
    seed: int,
    actions: int,
    budget: int,
    scenarios: int,
    width: int,
    density: float = 0.2,
    capacity_mode: str = "additive",
) -> NetworkInstance:
    """Scenario-rich layered network for scale tests.

    The construction combines a guaranteed backbone with sparse cross-layer
    alternatives, correlated regime shocks, and action bundles that improve
    different segments of latent paths.  It remains within the formal
    nonnegative integer additive-capacity model.
    """

    rng = random.Random(seed)
    source = 0
    layers = [list(range(1 + layer * width, 1 + (layer + 1) * width)) for layer in range(4)]
    sink = 1 + 4 * width
    edge_set = {(source, node) for node in layers[0]}
    edge_set.update((node, sink) for node in layers[-1])
    for layer in range(3):
        for index in range(width):
            edge_set.add((layers[layer][index], layers[layer + 1][index]))
        for u in layers[layer]:
            for v in layers[layer + 1]:
                if rng.random() < density:
                    edge_set.add((u, v))
    edges = tuple(sorted(edge_set))
    edge_index = {edge: index for index, edge in enumerate(edges)}

    nominal = []
    for u, v in edges:
        if u == source or v == sink:
            nominal.append(rng.randint(7, 14))
        else:
            nominal.append(rng.randint(2, 9))
    base = []
    regime_count = min(8, max(4, scenarios // 12))
    for scenario in range(scenarios):
        scenario_rng = random.Random(seed * 1_000_003 + scenario * 97)
        regime = scenario % regime_count
        row = []
        for index, (u, v) in enumerate(edges):
            value = nominal[index]
            endpoint = (u + v) % regime_count
            if endpoint == regime:
                value = max(0, int(round(value * scenario_rng.choice((0.25, 0.4, 0.55)))))
            elif scenario_rng.random() < 0.06:
                value = max(0, int(round(value * 0.5)))
            row.append(value)
        base.append(row)

    coverage_weights = [
        [random.Random(seed * 19_999 + scenario * 131 + edge).randint(3, 9) for edge in range(len(edges))]
        for scenario in range(scenarios)
    ]
    increments = []
    for action in range(actions):
        group = action % width
        segment = (action // width) % 5
        bundle_edges = []
        path = [layers[layer][(group + layer * (action % 3)) % width] for layer in range(4)]
        full_path = [(source, path[0])]
        full_path.extend((path[layer], path[layer + 1]) for layer in range(3))
        full_path.append((path[-1], sink))
        for local_segment, edge in enumerate(full_path):
            if edge in edge_index and (local_segment == segment or action % 7 == 0):
                bundle_edges.append(edge_index[edge])
        candidate_internal = [
            index
            for index, (u, v) in enumerate(edges)
            if u != source and v != sink and (u + 3 * v + action) % max(5, width // 2) == 0
        ]
        rng.shuffle(candidate_internal)
        bundle_edges.extend(candidate_internal[: max(3, width // 3)])
        bundle_edges = sorted(set(bundle_edges))
        action_rows = []
        preferred_regime = action % regime_count
        for scenario in range(scenarios):
            scenario_rng = random.Random(seed * 10_000_019 + action * 1009 + scenario)
            multiplier = 2 if scenario % regime_count == preferred_regime else 1
            row = [0] * len(edges)
            for index in bundle_edges:
                if scenario_rng.random() < (0.92 if multiplier == 2 else 0.75):
                    if capacity_mode == "max_coverage":
                        row[index] = coverage_weights[scenario][index]
                    else:
                        row[index] = multiplier * scenario_rng.randint(2, 7)
            action_rows.append(row)
        increments.append(action_rows)

    return NetworkInstance(
        name=f"large_{capacity_mode}_m{actions}_b{budget}_n{scenarios}_w{width}_s{seed}",
        node_count=sink + 1,
        source=source,
        sink=sink,
        edges=edges,
        base=_freeze(base),
        increments=tuple(_freeze(action) for action in increments),
        budget=budget,
        target=width * 9,
        risk_aversion=0.5,
        tail_fraction=0.2,
        family=f"large_layered_{capacity_mode}",
        seed=seed,
        capacity_mode=capacity_mode,
    )

def barrier_conflict_factorial(
    seed: int,
    high_barrier: bool,
    high_conflict: bool,
    budget: int = 4,
    scenarios: int = 8,
) -> NetworkInstance:
    """Strictly matched 2x2 mechanism instance.

    Twelve actions are arranged as four alternatives on each of three parallel
    source-sink channels.  In the low-barrier cells, one action reinforces both
    arcs of its channel.  In the high-barrier cells, prefix and suffix actions
    must be paired.  Each action has exactly the same total candidate capacity
    under the two barrier levels.  Conflict changes only the cross-scenario
    alignment of the two favored alternatives per channel; every scenario
    retains the same within-scenario multiset of action capacities.
    """

    channels = 3
    alternatives = 4
    actions = channels * alternatives
    source = 0
    middle = tuple(range(1, channels + 1))
    sink = channels + 1
    edges = tuple(
        edge
        for node in middle
        for edge in ((source, node), (node, sink))
    )
    base = tuple(tuple(1 for _ in edges) for _ in range(scenarios))
    high_weight = 7 + seed % 3
    low_weight = 1 + (seed // 3) % 2
    increments = []
    for action in range(actions):
        channel = action // alternatives
        alternative = action % alternatives
        rows = []
        for scenario in range(scenarios):
            if high_conflict:
                favored_prefix = (scenario + channel + seed) % 2
                favored_suffix = 2 + (scenario + 2 * channel + seed // 2) % 2
            else:
                favored_prefix = (channel + seed) % 2
                favored_suffix = 2 + (2 * channel + seed // 2) % 2
            weight = (
                high_weight
                if alternative in {favored_prefix, favored_suffix}
                else low_weight
            )
            row = [0] * len(edges)
            prefix_edge = 2 * channel
            suffix_edge = prefix_edge + 1
            if high_barrier:
                edge_index = prefix_edge if alternative < 2 else suffix_edge
                row[edge_index] = 2 * weight
            else:
                row[prefix_edge] = weight
                row[suffix_edge] = weight
            rows.append(row)
        increments.append(tuple(tuple(value for value in row) for row in rows))
    barrier_label = "highB" if high_barrier else "lowB"
    conflict_label = "highC" if high_conflict else "lowC"
    return NetworkInstance(
        name=f"factorial_{barrier_label}_{conflict_label}_s{seed}",
        node_count=sink + 1,
        source=source,
        sink=sink,
        edges=edges,
        base=base,
        increments=tuple(increments),
        budget=budget,
        target=24,
        risk_aversion=0.5,
        tail_fraction=0.25,
        family=f"barrier_conflict_{barrier_label}_{conflict_label}",
        seed=seed,
        capacity_mode="max_coverage",
    )
def normalized(net):
    # c_e=b_e+max_j d_je.  Each positive level contributes its increment
    # iff at least one selected action reaches the level. Parallel channels
    # use distinct subdivision vertices; two equal serial capacities transmit one channel.
    k=np.array(net.increments);base=np.array(net.base);parts=[];v=net.node_count
    for i,(u,w) in enumerate(net.edges):
        parts.append(((u,w),base[:,i],np.zeros_like(k[:,:,i])))
        levels=sorted(set(map(int,k[:,:,i].ravel()))-{0});prev=0
        for lev in levels:
            a=(k[:,:,i]>=lev)*(lev-prev);z=np.zeros(len(base),dtype=int)
            parts.extend([((u,v),z,a),((v,w),z,a)]);v+=1;prev=lev
    parts.sort(key=lambda t:t[0])
    return replace(net,node_count=v,edges=tuple(t[0] for t in parts),base=np.stack([t[1] for t in parts],axis=-1),increments=np.stack([t[2] for t in parts],axis=-1))

def bd_enum(project,start,limit):
    # Implemented comparator: enumerate the discrete Benders master, cache
    # the scenario envelopes and update only new cuts. No CPS support/filter.
    p=project; policies=list(itertools.combinations(range(p.m),p.B))
    idx=np.array(policies); env=np.full((p.n,len(idx)),2**55,dtype=np.int64)
    counts=[0]*p.n;iters=0;ub=None
    while time.monotonic()-start<limit:
        for j,rows in enumerate(p.targets):
            for b,g in rows[counts[j]:]:
                env[j]=np.minimum(env[j],int(b)+np.asarray(g,dtype=np.int64)[idx].sum(axis=1))
            counts[j]=len(rows)
        scores=p.score(env);i=int(np.argmax(scores));ub=int(scores[i]);iters+=1
        if ub<=p.L:break
        more=p.assess(policies[i],p.packed())
        if p.L>=ub:break
        if not more:raise ValueError('No separating cut for an optimistic master solution')
    if ub is None:raise TimeoutError('No complete initial master pass')
    return dict(status='CERTIFIED' if ub<=p.L else 'NOT_CERTIFIED',objective=p.L/p.scale,upper_bound=max(ub,p.L)/p.scale,policy=list(p.e.policy_best),iterations=iters,candidate_evals=p.exact,proof='explicit integer master')
