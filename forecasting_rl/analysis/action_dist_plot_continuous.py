"""
This script visualizes how a trained RL agent's continuous action outputs vary
as selected observation dimensions are systematically varied.

It generates an interactive heatmap showing one chosen action dimension across
pairs of observation variables, while allowing other observation dimensions
to be adjusted via sliders. This helps analyze the agent's policy smoothness,
sensitivity, and decision boundaries in observation space for continuous control.
"""

import argparse
import numpy as np
from stable_baselines3 import PPO
from tqdm import tqdm
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output
import gymnasium as gym


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        type=str,
        default="forl/training/LunarLanderContinuous-v3/PPO_h1_addpr_gamma0.99_seed0/best_model.zip",
    )
    parser.add_argument("--variable_obs", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--plane_vars", nargs=2, type=int, default=[4, 5])
    parser.add_argument("--expanders", type=int, nargs="+", default=[10, 10, 10, 10, 100, 100])
    parser.add_argument(
        "--minmax_values",
        type=float,
        nargs="+",
        default=[-0.5, 0.5, 0, 1.5, -0.5, 0.5, -1, 1, -1, 1, -1, 1]
    )
    parser.add_argument("--fixed_obs", type=int, nargs="+", default=[6, 7])
    parser.add_argument("--fixed_obs_values", type=float, nargs="+", default=[0.0, 0.0])
    parser.add_argument("--batch_size", type=int, default=1000)
    parser.add_argument("--action_index", type=int, default=0,
                        help="Which action dimension to visualize initially.")
    args = parser.parse_args()

    # reshape minmax_values back into pairs
    minmax_values = list(zip(args.minmax_values[::2], args.minmax_values[1::2]))

    assert len(args.variable_obs) == len(args.expanders)
    assert len(minmax_values) == len(args.variable_obs)
    assert len(args.fixed_obs) == len(args.fixed_obs_values)

    agent = PPO.load(args.run_dir, device="cpu")

    # Ensure continuous action space
    if not isinstance(agent.action_space, gym.spaces.Box):
        raise AssertionError("This script is intended for continuous (Box) action spaces.")

    # Determine observation dimensionality (support dict obs with 'base_observation')
    try:
        obs_dim = agent.observation_space.shape[0]
        dict_obs = False
    except Exception:
        obs_dim = agent.observation_space['base_observation'].shape[0]
        dict_obs = True

    # Check that each dim of the observation space is either variable or fixed
    obs_dims = list(range(obs_dim))
    for obs in args.variable_obs:
        obs_dims.remove(obs)
    for obs in args.fixed_obs:
        obs_dims.remove(obs)
    assert len(obs_dims) == 0, f"Uncovered obs dims: {obs_dims}"

    # Create base observation with fixed dimensions
    base_obs = np.zeros(obs_dim, dtype=np.float32)
    for obs_idx, value in zip(args.fixed_obs, args.fixed_obs_values):
        base_obs[obs_idx] = value

    # Helper mappings for variable dims
    plane_vars = args.plane_vars              # 2D visualization axes
    other_vars = [v for v in args.variable_obs if v not in plane_vars]  # slider-controlled vars
    var2idx = {v: i for i, v in enumerate(args.variable_obs)}

    def get_minmax(v):
        i = var2idx[v]
        return minmax_values[i]

    def get_res(v):
        i = var2idx[v]
        return args.expanders[i]

    # grids for the two plane axes
    xv, yv = plane_vars
    x_lo, x_hi = get_minmax(xv); x_res = get_res(xv); xs = np.linspace(x_lo, x_hi, x_res)
    y_lo, y_hi = get_minmax(yv); y_res = get_res(yv); ys = np.linspace(y_lo, y_hi, y_res)

    # Action dimension
    try:
        action_dim = agent.action_space.shape[0]
    except Exception:
        # fallback (should not really happen for Box)
        action_dim = 1
    if not (0 <= args.action_index < action_dim):
        print(f"Warning: --action_index {args.action_index} out of range, resetting to 0.")
        args.action_index = 0

    def batched_predict(obs_batch, batch_size):
        outs = []
        for i in range(0, len(obs_batch), batch_size):
            chunk = obs_batch[i:i+batch_size]
            if dict_obs:
                # Fill other dict keys with zeros; modify as needed for your setup
                n = chunk.shape[0]
                dict_in = {
                    'base_observation': chunk,
#                    'observation_1': np.zeros((n,2), dtype=np.float32),
                }
                a, _ = agent.predict(dict_in, deterministic=True)
            else:
                a, _ = agent.predict(chunk, deterministic=True)
            outs.append(a)
        acts = np.concatenate(outs, axis=0)
        if acts.ndim == 1:
            acts = acts[:, None]
        return acts  # shape (N, action_dim)

    def build_plane(obs_other_values, action_idx):
        """
        Build a 2D grid over obs[xv] and obs[yv], with other variable obs fixed
        to obs_other_values, and return the selected action dimension as a 2D array.
        """
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        n = X.size
        obs = np.tile(base_obs, (n, 1))
        obs[:, xv] = X.ravel()
        obs[:, yv] = Y.ravel()
        for v, val in obs_other_values.items():
            obs[:, v] = val

        acts = batched_predict(obs, args.batch_size)  # (n, action_dim)
        # select the chosen action dimension and reshape to 2D
        Z = acts[:, action_idx].reshape(len(ys), len(xs))
        return Z

    # ---- Dash app ----
    app = Dash(__name__)

    # Create sliders for all "other vars" (non-plane variable dims)
    slider_components = []
    for v in other_vars:
        lo, hi = get_minmax(v)
        s_res = get_res(v)
        step = (hi - lo) / max(s_res - 1, 1)
        slider_components.append(
            html.Div(
                style={"margin": "8px 0"},
                children=[
                    html.Div(f"obs[{v}]  (min={lo:.3f}, max={hi:.3f})"),
                    dcc.Slider(
                        id=f"slider-{v}",
                        min=lo, max=hi, step=step, value=(lo+hi)/2,
                        tooltip={"always_visible": False}
                    )
                ]
            )
        )

    # Initial values for non-plane vars
    init_other = {v: (get_minmax(v)[0]+get_minmax(v)[1])/2 for v in other_vars}
    Z0 = build_plane(init_other, args.action_index)

    # Action dimension selector
    action_selector = dcc.Dropdown(
        id="action-selector",
        options=[{"label": f"action[{i}]", "value": i} for i in range(action_dim)],
        value=args.action_index,
        clearable=False,
        style={"width": "200px"}
    )

    fig = go.Figure(
        data=[go.Heatmap(z=Z0, x=xs, y=ys, colorbar=dict(title=f"action[{args.action_index}]"))],
        layout=go.Layout(
            title=f"Action map — obs[{xv}] vs obs[{yv}] (action[{args.action_index}])",
            xaxis_title=f"obs[{xv}]",
            yaxis_title=f"obs[{yv}]"
        )
    )

    app.layout = html.Div(
        style={"maxWidth": "1000px", "margin": "0 auto", "fontFamily": "sans-serif"},
        children=[
            html.H3("Continuous RL Action Map with Multi-Sliders"),
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "16px"},
                children=[
                    html.Div("Select action dimension:"),
                    action_selector,
                ]
            ),
            dcc.Graph(id="action-map", figure=fig, responsive=True, style={"height": "70vh"}),
            html.H4("Other observation dimensions (sliders)"),
            html.Div(slider_components)
        ]
    )

    # Build callback Inputs dynamically: first action selector, then sliders
    slider_inputs = [Input(f"slider-{v}", "value") for v in other_vars]

    @app.callback(
        Output("action-map", "figure"),
        [Input("action-selector", "value")] + slider_inputs
    )
    def update_heatmap(action_idx, *vals):
        other_vals = {v: float(val) for v, val in zip(other_vars, vals)}
        Z = build_plane(other_vals, action_idx)
        fig = go.Figure(
            data=[go.Heatmap(z=Z, x=xs, y=ys, colorbar=dict(title=f"action[{action_idx}]"))],
            layout=go.Layout(
                title=f"Action map — obs[{xv}] vs obs[{yv}] (action[{action_idx}])",
                xaxis_title=f"obs[{xv}]",
                yaxis_title=f"obs[{yv}]"
            )
        )
        return fig

    app.run(debug=False, port=8000)


if __name__ == "__main__":
    main()
