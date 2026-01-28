"""
This script visualizes how a trained RL agent's action outputs vary as selected observation dimensions are systematically varied.
It generates interactive heatmaps or plots showing the agent's action distribution across pairs of observation variables,
while allowing other observation dimensions to be fixed or adjusted via sliders. This helps to analyze the agent's policy smoothness,
sensitivity, and decision boundaries in observation space.
"""

import argparse
import numpy as np
from stable_baselines3 import PPO
from tqdm import tqdm
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
    )
    parser.add_argument("--variable_obs", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--plane_vars", nargs=2, default=[4, 5])
    parser.add_argument("--expanders", type=int, nargs="+", default=[10, 10, 10, 10, 100, 100])
    parser.add_argument(
        "--minmax_values",
        type=float,
        nargs="+",
        default=[-0.5, 0.5, 0, 1.5, -0.5, 0.5, -1, 1, -1, 1, -1, 1]
    )
    parser.add_argument("--fixed_obs", type=int, nargs="+", default=[6, 7])
    parser.add_argument("--fixed_obs_values", type=float, nargs="+", default=[ 0.0, 0.0])
    parser.add_argument("--batch_size", type=int, default=1000)
    args = parser.parse_args()

    # reshape minmax_values back into pairs
    minmax_values = list(zip(args.minmax_values[::2], args.minmax_values[1::2]))

    assert len(args.variable_obs) == len(args.expanders)
    assert len(minmax_values) == len(args.variable_obs)
    assert len(args.fixed_obs) == len(args.fixed_obs_values)

    agent = PPO.load(args.run_dir, device="cpu")

    # check that each dim of the observation space is either variable or fixed
    try: 
        obs_dims = list(range(agent.observation_space.shape[0]))
    except:
        obs_dims = list(range(agent.observation_space['base_observation'].shape[0]))
    for obs in args.variable_obs:
        obs_dims.remove(obs)
    for obs in args.fixed_obs:
        obs_dims.remove(obs)
    assert len(obs_dims) == 0, f"Uncovered obs dims: {obs_dims}"

    # create the full grid for variable obs
    grids = [
        np.linspace(low, high, num)
        for (low, high), num in zip(minmax_values, args.expanders)
    ]
    mesh = np.meshgrid(*grids)
    var_grid = np.stack(mesh, axis=-1).reshape(-1, len(args.variable_obs))

    # now create the full obs vectors
    n_samples = var_grid.shape[0]
    try:
        obs_grid = np.zeros((n_samples, agent.observation_space.shape[0]))
    except:
        obs_grid = np.zeros((n_samples, agent.observation_space['base_observation'].shape[0]))

    # fill variable obs
    for i, obs_idx in enumerate(args.variable_obs):
        obs_grid[:, obs_idx] = var_grid[:, i]

    # fill fixed obs
    for obs_idx, value in zip(args.fixed_obs, args.fixed_obs_values):
        obs_grid[:, obs_idx] = value
    
    # batch the obs_grid
    batches = [obs_grid[i:i+args.batch_size] for i in range(0, n_samples, args.batch_size)]

    # get the actions for the agent
    actions = []
    for batch in tqdm(batches):
        try:
            actions.extend(agent.predict(batch)[0].tolist())
        except:
            actions.extend(agent.predict({'base_observation': batch, 'observation_1': np.zeros((batch.shape[0], 1))}, deterministic=True)[0].tolist())


    plane_vars = args.plane_vars              # 2D visualization axes
    other_vars = [v for v in args.variable_obs if v not in plane_vars]             # all remaining variable dims -> sliders
    var2idx = {v: i for i, v in enumerate(args.variable_obs)}

    def get_minmax(v):
        i = var2idx[v]
        return minmax_values[i]

    def get_res(v):
        i = var2idx[v]
        return args.expanders[i]

    try:
        obs_dim = agent.observation_space.shape[0]
    except:
        obs_dim = agent.observation_space['base_observation'].shape[0]
    base_obs = np.zeros(obs_dim, dtype=np.float32)
    for obs_idx, value in zip(args.fixed_obs, args.fixed_obs_values):
        base_obs[obs_idx] = value

    # grids for the two plane axes
    xv, yv = plane_vars
    x_lo, x_hi = get_minmax(xv); x_res = get_res(xv); xs = np.linspace(x_lo, x_hi, x_res)
    y_lo, y_hi = get_minmax(yv); y_res = get_res(yv); ys = np.linspace(y_lo, y_hi, y_res)

    def batched_predict(obs_batch, batch_size):
        outs = []
        for i in range(0, len(obs_batch), batch_size):
            chunk = obs_batch[i:i+batch_size]
            try:
                a, _ = agent.predict(chunk, deterministic=True)
            except:
                a, _ = agent.predict({'base_observation': chunk, 'observation_1': np.zeros((chunk.shape[0], 1))}, deterministic=True)
            outs.append(a)
        return np.concatenate(outs, axis=0)

    def build_plane(obs_other_values):
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        n = X.size
        obs = np.tile(base_obs, (n, 1))
        obs[:, xv] = X.ravel()
        obs[:, yv] = Y.ravel()
        for v, val in obs_other_values.items():
            obs[:, v] = val
        try:
            acts = batched_predict(obs, args.batch_size).reshape(len(ys), len(xs))
        except:
            acts = batched_predict(obs, args.batch_size)[:, 0].reshape(len(ys), len(xs))
        return acts

    # ---- Dash app ----
    app = Dash(__name__)
    slider_components = []

    # Create one slider per "other var"
    for v in other_vars:
        lo, hi = get_minmax(v)
        s_res = get_res(v)
        # nice step aligned with your expanders resolution
        step = (hi - lo) / max(s_res - 1, 1)
        slider_components.append(
            html.Div(
                style={"margin":"8px 0"},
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

    # initial surface
    init_other = {v: (get_minmax(v)[0]+get_minmax(v)[1])/2 for v in other_vars}
    Z0 = build_plane(init_other)

    fig = go.Figure(
        data=[go.Heatmap(z=Z0, x=xs, y=ys, colorbar=dict(title="Action"))],
        layout=go.Layout(
            title=f"Action map — obs[{xv}] vs obs[{yv}]",
            xaxis_title=f"obs[{xv}]", yaxis_title=f"obs[{yv}]"
        )
    )

    app.layout = html.Div(
        style={"maxWidth":"1000px","margin":"0 auto","fontFamily":"sans-serif"},
        children=[
            html.H3("RL Action Map with Multi-Sliders"),
            dcc.Graph(id="action-map", figure=fig, responsive=True, style={"height":"70vh"}),
            html.Div(slider_components)
        ]
    )

    # build callback Inputs dynamically
    inputs = [Input(f"slider-{v}", "value") for v in other_vars]

    @app.callback(
        Output("action-map", "figure"),
        inputs
    )
    def update_heatmap(*vals):
        # map slider values back to var indices
        other_vals = {v: float(val) for v, val in zip(other_vars, vals)}
        Z = build_plane(other_vals)
        # keep axes/labels stable; just update heatmap
        fig = go.Figure(
            data=[go.Heatmap(z=Z, x=xs, y=ys, colorbar=dict(title="Action"))],
            layout=go.Layout(
                title=f"Action map — obs[{xv}] vs obs[{yv}]",
                xaxis_title=f"obs[{xv}]",
                yaxis_title=f"obs[{yv}]"
            )
        )
        return fig

if __name__ == "__main__":
    app.run(debug=False)