import torch
import torch.nn as nn
from contextlib import contextmanager
import numpy as np

@contextmanager
def capture_actor_inputs(agent, to_numpy=True):
    """
    Capture:
      1..L  : inputs to each Linear in policy_net (forward order)
      L+1   : input to action_net
      L+2=n : output of action_net
    Returns (feats, meta) where:
      - feats: dict[int, np.ndarray or Tensor]
      - meta['layers']: index -> label
    """
    policy = agent.policy
    feats = {}
    meta = {"layers": {}}
    handles = []

    def store(idx, x):
        x = x.detach().cpu()
        feats[idx] = x.numpy() if to_numpy else x

    def make_pre_hook(idx):
        def pre_hook(mod, inputs):
            # inputs is a tuple; for Linear it's (features,)
            store(idx, inputs[0])
        return pre_hook

    def make_post_hook(idx):
        def post_hook(mod, inputs, output):
            y = output if isinstance(output, torch.Tensor) else output[0]
            store(idx, y)
        return post_hook

    if hasattr(policy, "mlp_extractor"):
        # Only the Linear layers in the policy MLP, in forward order
        linear_children = [(name, mod)
                        for name, mod in policy.mlp_extractor.policy_net.named_children()
                        if isinstance(mod, nn.Linear)]

        # 1..L: inputs to each Linear in policy_net
        for idx, (name, mod) in enumerate(linear_children, start=1):
            handles.append(mod.register_forward_pre_hook(make_pre_hook(idx)))
            meta["layers"][idx] = f"mlp_extractor.policy_net.{name} (in)"

        # L+1: input to action_net
        idx_in_head = len(linear_children) + 1
        handles.append(policy.action_net.register_forward_pre_hook(make_pre_hook(idx_in_head)))
        meta["layers"][idx_in_head] = "action_net (in)"

        # L+2 (= n): output of action_net
        idx_out_head = idx_in_head + 1
        handles.append(policy.action_net.register_forward_hook(make_post_hook(idx_out_head)))
        meta["layers"][idx_out_head] = "action_net (out)"
    
    else: # dqn case with q_net
        # Only the Linear layers in the policy MLP, in forward order
        linear_children = [(name, mod)
                        for name, mod in policy.q_net.q_net.named_children()
                        if isinstance(mod, nn.Linear)]

        # 1..L: inputs to each Linear in q_net
        for idx, (name, mod) in enumerate(linear_children, start=1):
            handles.append(mod.register_forward_pre_hook(make_pre_hook(idx)))
            meta["layers"][idx] = f"q_net.q_net.{name} (in)"

        # # L+1: input to q_net
        # idx_in_head = len(linear_children) + 1
        # handles.append(policy.q_net.q_net.register_forward_pre_hook(make_pre_hook(idx_in_head)))
        # meta["layers"][idx_in_head] = "q_net (in)"

        # L+2 (= n): output of q_net
        idx_out_head = len(linear_children) + 1
        handles.append(policy.q_net.q_net.register_forward_hook(make_post_hook(idx_out_head)))
        meta["layers"][idx_out_head] = "q_net (out)"

    try:
        yield feats, meta
    finally:
        for h in handles:
            h.remove()

import numpy as np
from typing import Dict, List, Tuple

def prepare_layer_features(hidden_features: List[Dict[int, np.ndarray]],
                           prefix: str = "features_",
                           cast_float32: bool = True
                           ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """
    Turn list[dict[int->ndarray]] into a dict {f'{prefix}{idx}': stacked_array}
    without writing to HDF5. You can then create datasets yourself.

    Returns:
      arrays_by_name: { 'features_1': (T, ...), ..., 'features_n': (T, ...) }
      meta: {
        'layer_indices': [1, 2, ..., n],
        'name_map': { 1: 'features_1', ..., n: 'features_n' }
      }
    """
    if not hidden_features:
        raise ValueError("hidden_features is empty")

    layer_indices = sorted(hidden_features[0].keys())
    arrays_by_name: Dict[str, np.ndarray] = {}
    name_map: Dict[int, str] = {}

    for i in layer_indices:
        arrs = [np.asarray(step[i]) for step in hidden_features]
        stacked = np.stack(arrs, axis=0)  # (T, ...)
        if cast_float32 and stacked.dtype == np.float64:
            stacked = stacked.astype(np.float32, copy=False)
        name = f"{prefix}{i}"
        arrays_by_name[name] = stacked
        name_map[i] = name

    meta = {"layer_indices": layer_indices, "name_map": name_map}
    return arrays_by_name, meta


def reconstruct_layer_features(container_with_keys,  # e.g. h5py.File or Group or dict
                               prefix: str = "features_"
                               ) -> Tuple[List[Dict[int, np.ndarray]], List[int]]:
    """
    Rebuild list[dict[int->ndarray]] from any mapping-like container that
    supports .keys() and __getitem__ (e.g., an h5py.File or Group).

    Returns:
      hidden_features: list[dict[int->ndarray]] (one dict per timestep)
      layer_indices:   sorted list of layer indices
    """
    # Find all feature datasets and parse their numeric suffix
    names = [k for k in container_with_keys.keys() if str(k).startswith(prefix)]
    layer_indices = sorted(int(str(n).split(prefix, 1)[1]) for n in names)

    # Load arrays per layer
    per_layer = {i: container_with_keys[f"{prefix}{i}"][...] for i in layer_indices}
    T = next(iter(per_layer.values())).shape[0]

    # Rebuild list-of-dicts per timestep
    hidden_features: List[Dict[int, np.ndarray]] = []
    for t in range(T):
        d = {i: per_layer[i][t] for i in layer_indices}
        hidden_features.append(d)

    return hidden_features, layer_indices
