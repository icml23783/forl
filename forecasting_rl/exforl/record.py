"""
This file is used to record transitions of the environment while an trained agent is running.
Those transitions are then used to train a world model.
"""

import argparse
import gymnasium as gym
import h5py
import json 
import numpy as np
import os
import sys
from stable_baselines3 import A2C, DQN, PPO
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forl"))
from common.helpers import flatten_with_meta
from common.utils import create_environment
from wmu.feature_hooks import capture_actor_inputs, prepare_layer_features
from forecasting_rl.forl.utils import make_prediction_env
from common.utils import resolve_group_name_dirs
import multiprocessing

def create_dataset(
    env_id: str,
    agent_path: str,
    num_transitions: int,
    dataset_type: str,
    experiment_dir: str,
    num_episodes: int = 0,
    forecasting_agent: bool = False,
    **kwargs
):

    # create the env
    if forecasting_agent:
        env = make_prediction_env(env_id, **kwargs, test=True, record_video=False)
    else:
        env = create_environment(env_id)
        meta_obs = None
    observation, info = env.reset()

    # load the agent
    if agent_path is not None:
        try:
            agent = PPO.load(agent_path, device="cpu")
        except:
            try:
                agent = DQN.load(agent_path, device="cpu")
            except:
                agent = A2C.load(agent_path, device="cpu")
    else:
        agent = None
    
    observations = []
    actions = []
    if forecasting_agent:
        action_predictions = []
    rewards = []
    hidden_features = []
    dones = []
    episode = []

    episode_counter = 0
    layer_names = None  # will be filled on first forward

    with tqdm(total=num_transitions, desc="Collecting transitions", unit="transitions", mininterval=60) as pbar:
        while (num_episodes == 0 and len(observations) < num_transitions) or (num_episodes != 0 and episode_counter < num_episodes):
            done = False
            truncated = False
            while not (done or truncated):
                pbar.update(1)
                if agent is None:
                    action = env.action_space.sample()
                    feats = {}
                else:
                    # capture inputs to all policy layers + action_net (numeric keys 1..n)
                    with capture_actor_inputs(agent, to_numpy=True) as (feats, meta):
                        if observation.shape != agent.observation_space.shape:
                            observation = observation.reshape(agent.observation_space.shape)
                        action, _ = agent.predict(observation, deterministic=True)
                    if layer_names is None:
                        layer_names = meta["layers"]  # keep for debugging/interpretation
                
                if forecasting_agent and isinstance(observation, dict):
                    flatten_obs, meta_obs = flatten_with_meta(observation)
                    observations.append(flatten_obs)
                else:
                    observations.append(observation)

                observation, reward, done, truncated, info = env.step(action)

                if forecasting_agent:  # only save the action info actually set in the env
                    if isinstance(agent.action_space, gym.spaces.Discrete):
                        actions.append(action[0])
                        action_predictions.append(action[1:])
                    else:
                        actions.append(action[: int(agent.action_space.shape[0] / kwargs["forecast_horizon"])])
                        action_predictions.append(action[int(agent.action_space.shape[0] / kwargs["forecast_horizon"]):])
                else:
                    actions.append(action)             

                rewards.append(reward)
                dones.append(done)
                episode.append(episode_counter)
                hidden_features.append(feats)

                if done or truncated:
                    episode_counter += 1
                    observation, _ = env.reset()

            pbar.set_description(f"Episode {episode_counter}")
        pbar.close()

    # save the dataset
    arrays_by_name, meta = prepare_layer_features(hidden_features, prefix="features_")

    dataset_name = f'dataset_{dataset_type}.h5' if dataset_type != "episodes" else f'dataset_{num_episodes}episodes.h5'
    with h5py.File(os.path.join(experiment_dir, dataset_name), "w") as f:
        f.create_dataset('observations', data=np.array(observations))
        f.create_dataset('actions', data=np.array(actions))
        f.create_dataset('rewards', data=np.array(rewards))
        f.create_dataset('dones', data=np.array(dones))
        f.create_dataset('episode', data=np.array(episode))
        if forecasting_agent:
            f.create_dataset('action_predictions', data=np.array(action_predictions))
        for name, arr in arrays_by_name.items():
            f.create_dataset(name, data=arr, compression="gzip", compression_opts=4,
                            shuffle=True, chunks=True)

        f.create_dataset('feature_layer_indices', data=np.array(meta['layer_indices'], dtype=np.int32))

        if meta_obs is not None:
            meta_json = json.dumps(meta_obs, indent=4)
            f.create_dataset('meta_obs', data=np.bytes_(meta_json))
    print(f"Dataset saved to {os.path.join(experiment_dir, dataset_name)}")

def generate_dataset(agent_path: str, num_transitions: list[int], dataset_type: list[str], num_episodes: int = 0):
    experiment_dir = os.path.dirname(agent_path)
    if os.path.split(agent_path)[-1] == "final.zip":
        agent_config_path = os.path.join(os.path.dirname(agent_path), "config.json")
    else:
        agent_config_path = os.path.join(os.path.dirname(os.path.dirname(agent_path)), "config.json")
    with open(agent_config_path, "r") as f:
        agent_config = json.load(f)

    # create the experiment dir
    # experiment_dir = os.path.join("wmu", "recordings", agent_config["env_id"], f'{time.strftime("%Y%m%d_%H%M%S")}')
    experiment_dir = os.path.join(os.path.dirname(agent_path), "transition_recording")
    os.makedirs(experiment_dir, exist_ok=True)

    # store the config
    config = {
        'env_id': agent_config["env_id"],
        'agent_path': agent_path,
        'num_transitions_training': num_transitions[0],
        'num_transitions_validation': num_transitions[1],
        'num_transitions_testing': num_transitions[2]
    }
    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    if "forecast_horizon" in agent_config:
        forecasting_agent = True
    else:
        forecasting_agent = False
    
    if 'experiment_dir' in agent_config:
        del agent_config['experiment_dir']
    
    if num_episodes != 0:
        create_dataset(
            env_id=agent_config["env_id"],
            agent_path=agent_path,
            num_episodes=num_episodes,
            num_transitions=0,
            dataset_type="episodes",
            experiment_dir=experiment_dir,
            forecasting_agent=forecasting_agent,
            **agent_config
        )
    else:
        for i, (t, n) in enumerate(zip(dataset_type, num_transitions)):
            agent_config["seed"] = 420+i
            create_dataset(
                agent_path=agent_path,
                num_transitions=n,
                dataset_type=t,
                experiment_dir=experiment_dir,
                forecasting_agent=forecasting_agent,
                **agent_config
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=False, default=None)
    parser.add_argument("--group_name", type=str, required=False, default=None)
    parser.add_argument("--base_path", type=str, required=False, default=None)
    parser.add_argument("--max_processes", type=int, required=False, default=32)
    
    parser.add_argument("--num_episodes", type=int, default=0)
    parser.add_argument("--num_transitions_training", type=int, required=False, default=100000)
    parser.add_argument("--num_transitions_validation", type=int, required=False, default=50000)
    parser.add_argument("--num_transitions_testing", type=int, required=False, default=50000)
    args = parser.parse_args()

    dirs = resolve_group_name_dirs(args)
    print(f'Running generate_dataset for {len(dirs)} directories with {args.max_processes} processes')

    # --- pick whether to use final.zip or best_bc.zip ---
    try:
        updated_dirs = [os.path.join(d, "final.zip") for d in dirs]
        assert os.path.exists(updated_dirs[0]), f"Final zip not found in {updated_dirs[0]}"
    except Exception:
        updated_dirs = [os.path.join(d, "best_bc.zip") for d in dirs]
    dirs = updated_dirs

    # --- worker function that returns result instead of mutating shared state ---
    def run_generate_dataset(agent_path):
        generate_dataset(
                agent_path=agent_path,
                num_transitions=[
                    args.num_transitions_training,
                    args.num_transitions_validation,
                    args.num_transitions_testing
                ],
                dataset_type=["training", "validation", "testing"],
                num_episodes=args.num_episodes
            )
        return (agent_path, True, None)
        # try:
            
        # except Exception as e:
        #     return (agent_path, False, str(e))

    # --- run sequentially or in parallel ---
    if args.max_processes == 1 or len(dirs) == 1:
        results = [run_generate_dataset(d) for d in dirs]
    else:
        import multiprocessing
        with multiprocessing.Pool(processes=args.max_processes) as pool:
            results = pool.map(run_generate_dataset, dirs)

    # --- collect failures ---
    failed_runs = [d for d, success, err in results if not success]
    for d, success, err in results:
        if not success:
            print(f"Failed to run generate_dataset for {d}: {err}")
        else:
            print(f"Successfully ran generate_dataset for {d}")

    print(f"Summary: {len(failed_runs)} failed out of {len(dirs)}")
    if failed_runs:
        print("Failed runs:", failed_runs)
