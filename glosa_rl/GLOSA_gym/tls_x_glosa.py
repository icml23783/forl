import os
import gymnasium as gym
from stable_baselines3 import PPO
import torch
from gymnasium.wrappers import FlattenObservation
import libsumo as traci
import numpy as np
from tls_rl.SUMO_gym.environment import ParallelSumoPhaseTlEnv
from tls_rl.utilss.utils_ import add_scenario_configs, add_prediction_configs, read_config_file
from tls_rl.utilss.tl import get_tl_infos
from tls_rl.utilss.utils_ import convert_to_interpreted_dict, convert_integers
from tls_rl.utilss.prediction import TlsPredictionInterpreter   

from forecasting_rl.forecap.wrappers import PredictionWrapper
from forecasting_rl.world_model.feature_hooks import capture_actor_inputs

from forecasting_rl.supervised_forecasting.inference import SAPRunner

class TlsXGlosaWrapper(gym.Wrapper):
    """
    This wrapper extends the GLOSA environment to include the traffic light systems which is controlled by an parallel rl agent.
    """
    def __init__(self, env: gym.Env, config: dict):
        super().__init__(env)
        self.config = config
        self.forecasting_output = self.config.get('tls_x_glosa', 'forecasting_type')
        assert self.forecasting_output in ['deterministic_sap', 'deterministic', 'deterministic_interpreted', 'probabilities', 'feature_hooking'], \
             "Currently only deterministic_sap, deterministic, deterministic_interpreted, probabilities and feature hooking are supported"
        """
        0 - deterministic_sap: the argmax action of the sap is passed to the tls interpreter to indicate in a [0,1] phase sequence for the respective index
        1 - deterministic: the argmax actions are passed to the tls interpreter  to indicate in a [0,1] phase sequence for the respective index
        2 - deterministic_interpreted: determinsitc actions are passed, but they are cut if the actions_probs_t (wich [somehow] represents the confidence of the action) is below a threshold --> threhold currently fixed to xxx
        3 - probabilities: the action_probs of the actions are passed to the action interpreter to indicate in a [0-1] range how likely teh next action is to be the correct one
        4 - feature_hooking: the intermedite featues of the nn of the rl agend are hooked during the foreward pass --> depth currently fixed to 3 (input into the last layer which is the action net)
        """
        if self.forecasting_output == 'deterministic_sap':
            assert self.config.get('tls_x_glosa', 'sap_path') is not None, "SAP path is not set"
            self.sap_runner = SAPRunner(self.config.get('tls_x_glosa', 'sap_path'), device='cuda' if torch.cuda.is_available() else 'cpu')
        self.create_tls_env_agent() # --> creates the tls env and the tls agent

        self.tls_agent_frequency = self.tls_config.getint('simulation', 'green_duration')
        self.frequency_counter = 0

        self.tls_state, tls_info = self.tls_env.reset()

        self.prediction_accuracy = {}

    
    def step(self, glosa_action):
        if self.frequency_counter % self.tls_agent_frequency == 0:
            # Get the current tls action from the last tls_obs
            if 'J2' in self.tls_state:
                self.tls_state = self.tls_state['J2']
            tls_action, _ = self.tls_agent.predict(self.tls_state, deterministic=True)

            # extract the action that is really set in the tls env
            tls_action_to_set = tls_action[0]

            # set the action to the tls env
            if isinstance(self.tls_env, PredictionWrapper):
                self.tls_env.unwrapped.set_action(tls_action_to_set)
            else:
                self.tls_env.set_action(tls_action_to_set)

            # store the action
            self.action_storage.append(tls_action)
            if self.forecasting_output == 'deterministic_sap':
                self.sap_runner.add_transition(self.tls_state, tls_action)
                if self.sap_runner.is_ready():
                    communicating_tls_action = self.sap_runner.predict()
                    # add the current action that is set in the env to the communicating_tls_action
                    communicating_tls_action = np.concatenate([np.array([tls_action_to_set]), communicating_tls_action])
                else:
                    # only communicate the current action that is set in the env
                    communicating_tls_action = np.array([tls_action_to_set])
            
            if self.forecasting_output == 'deterministic':
                communicating_tls_action = tls_action
            
            if self.forecasting_output == 'deterministic_interpreted':
                raise NotImplementedError("Deterministic interpreted is not implemented yet")

            if self.forecasting_output == 'probabilities':
                with torch.no_grad():
                    dist = self.tls_agent.policy.get_distribution(self.tls_agent.policy.obs_to_tensor(self.tls_state)[0]).distribution
                    probs = [d.probs.cpu().numpy() for d in dist]
                    communicating_tls_action = probs
            
            if self.forecasting_output == 'feature_hooking':
                with capture_actor_inputs(self.tls_agent, to_numpy=True) as (feats, meta):
                    tls_action, _ = self.tls_agent.predict(self.tls_state, deterministic=True)
                communicating_tls_action = feats[3] # TODO make this more general by using the meta data

            # set the action to the tls prediction interpreter
            self.tls_prediction_interpreter.set_actions(communicating_tls_action)

        # Step the glosa env and progress the simulation
        step_result = self.env.step(glosa_action)
        obs, reward, done, truncated, info = step_result

        if self.frequency_counter % self.tls_agent_frequency == 0:
            # get the new tls state from the tls env
            tls_state = self.tls_env.get_state(tls_action)
            self.tls_state = tls_state

        self.frequency_counter += 1

        return obs, reward, done, truncated, info
    
    def reset(self, **kwargs):
        self.tls_state, tls_info = self.tls_env.reset()
        
        state, info = self.env.reset(**kwargs)
        if hasattr(self, 'sap_runner'):
            self.sap_runner.reset()
        return state, info
    
    def create_tls_env_agent(self):
        # gather the tls_config from the trained tls agent
        self.tls_agent_path = self.config.get('tls_x_glosa', 'tls_agent_path')
        experiment_dir = os.path.dirname(self.tls_agent_path)
        generated_env_dir = os.path.join(experiment_dir, 'generated_environment')
        config_dir = os.path.join(generated_env_dir, os.listdir(generated_env_dir)[0])
        self.tls_config = read_config_file(os.path.join(config_dir, 'train_config.ini'))
        observation_type = self.tls_config.get('RL-Training', 'observation_type')
        observation_config = read_config_file(os.path.join(config_dir, f'{observation_type}_configs.ini'))
        self.tls_config._sections.update(observation_config._sections)
        self.tls_config = add_scenario_configs(self.tls_config, path=os.path.join(os.path.dirname(__file__), '..', '..', 'tls_rl', 'configs', 'simulation_configurations.yaml'))
        self.tls_config = add_prediction_configs(self.tls_config, path=os.path.join(experiment_dir, 'config.json'))

        tl_phases = 4
        tl_indexes = 12

        # create the base tls environment
        self.tls_env = ParallelSumoPhaseTlEnv(
            config=self.tls_config,
            traffic_light={"J2": {'phases': tl_phases, 'indexes': tl_indexes}},
            sumo_path=self.env.sumo_path,
            env_num=0, 
        )

        # additonally flatten the observation space
        self.tls_env = FlattenObservation(self.tls_env)

        # wrap the env into the prediction env
        self.tls_env = PredictionWrapper(self.tls_env, **convert_integers(self.tls_config._sections['prediction']))

        # load the tls agent
        self.tls_agent = PPO.load(self.tls_agent_path)


        # initialize the tls prediction interpreter
        self.tls_prediction_interpreter = TlsPredictionInterpreter(
            config=self.tls_config,
            net_file=self.config.get('Simulation', 'net_file'), 
            intersection="J2",
            forecasting_output=self.forecasting_output
        )
        self.env.tl_tracker.rl_tls = True # tells the tls tracker that the tls is controlled by an rl agent
        self.env.tl_tracker.tls_rl_interpreter = self.tls_prediction_interpreter

        self.action_storage = []