from collections import deque
from typing import Dict as DictType, List, Tuple, Union

import gymnasium as gym
import numpy as np
import torch

from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor


class PredictionWrapper(gym.Wrapper):
    """
    A wrapper that extends environment actions to include predictions of future actions.

    This wrapper modifies the action space to accommodate both immediate actions and predictions
    for future timesteps. For each step, the agent provides a vector containing the current
    action to execute plus predicted actions for the next N timesteps, where N is defined by
    prediction_horizon.

    The wrapper maintains a buffer of previous predictions to enable reward calculation based
    on prediction accuracy. Predicted actions are stored in the info dictionary returned by
    step() for evaluation.

    Args:
        env: The environment to wrap.
        forecast_horizon: The number of timesteps to predict.
        forecasting_penalty: The penalty for incorrect predictions.
        forecasting_penalty_decay: The decay factor for the penalty.
        forecasting_penalty_delay: The delay before applying the penalty.
        add_predictions_to_state: Whether to add the predictions to the state.
        direct_penalty: Whether to directly penalize the agent for incorrect predictions at the step function.
    """
    def __init__(
        self,
        env: gym.Env,
        forecast_horizon: int,
        forecasting_penalty: float,
        forecasting_penalty_decay: float,
        forecasting_penalty_delay: int,
        add_predictions_to_state: bool,
        direct_penalty: bool,
        **kwargs
    ):
        super().__init__(env)
        self.forecast_horizon = forecast_horizon
        self.forecasting_penalty = forecasting_penalty
        self.forecasting_penalty_decay = forecasting_penalty_decay
        self.forecasting_penalty_delay = forecasting_penalty_delay
        self.add_predictions_to_state = add_predictions_to_state
        self.direct_penalty = direct_penalty
        self.step_counter = 0
        # Adapt the action space
        self.action_space, self.original_action_space = self._adapt_action_space(env.action_space)
        self.actiondim = int(np.prod(self.original_action_space.shape)) \
                                if isinstance(self.original_action_space, gym.spaces.Box) else 1

        # Adapt the observation space if the predictions are added to the state
        if self.add_predictions_to_state:
            self.observation_space = self._adapt_observation_space(env.observation_space)
        else:
            # still change the action space to an dict observation
            self.observation_space = gym.spaces.Dict({'base_observation': env.observation_space})

        # Initialize the action buffer
        self.old_prediction_set = deque([None for _ in range(self.forecast_horizon - 1)], maxlen=self.forecast_horizon - 1)
        self.info = None
        # Initialize the log prob buffer
        self.log_prob_buffer = None

    def step(self, action):
        """
        Execute the action on the environment and update the action buffer.

        The action is a vector containing both the immediate action(s) and future predicted actions.
        The first element(s) is executed on the environment, while the remaining elements
        are stored in the info dict as predictions.

        Args:
            action (numpy.ndarray): Vector of actions, where action[0] is executed and
                                  action[1:] are predictions for future timesteps

        Returns:
            tuple: (next_state, reward, terminated, truncated, info) following Gym API
        """
        if isinstance(self.env.action_space, gym.spaces.Box):
            action_to_execute = action[:self.env.action_space.shape[0]]
        else:
            action_to_execute = action[0]

        next_state, reward, terminated, truncated, info = self.env.step(action_to_execute)

        if isinstance(self.env.action_space, gym.spaces.Box):
            info['predicted_actions'] = action[self.env.action_space.shape[0]:]
        else:
            info['predicted_actions'] = action[1:]

        info['rl_reward'] = reward

        if isinstance(self.env.action_space, gym.spaces.Box):
            prediction_rewards, predictions = self._get_prediction_reward_continuous(action)
        else:
            prediction_rewards, predictions = self._get_prediction_reward(action)

        info['prediction_rewards'] = prediction_rewards
        info['predictions'] = predictions

        info['total_reward'] = reward + sum(prediction_rewards.values())

        if self.log_prob_buffer is not None:
            info['log_prob'] = self.log_prob_buffer

        # Adapt the next state by adding the predictions to the state if the flag is set
        if self.add_predictions_to_state:
            if not isinstance(next_state, dict):
                next_state = {"base_observation": next_state}
            for i in range(self.forecast_horizon - 1):
                if isinstance(self.original_action_space, gym.spaces.Box):
                    split_actions = action.reshape(self.forecast_horizon, self.actiondim)[i+1]
                    next_state[f"observation_{i+1}"] = split_actions
                else:
                    next_state[f"observation_{i+1}"] = [action[i+1]]
        else:
            next_state = {"base_observation": next_state}

        if self.direct_penalty:
            if self.step_counter > self.forecasting_penalty_delay:
                reward = reward + sum(prediction_rewards.values())

        return next_state, reward, terminated, truncated, info

    def get_state(self, action):
        """
        This function is needed for environments like the tls env where the we have an parallel environment handling the step function and we just need to return
        the proper state representation
        """
        base_state = self.env.unwrapped.get_state()["J2"]
        # flatten the state if it is a dict
        dict_order = list(self.unwrapped.observation_space.keys())
        base_state = {k: base_state[k] for k in dict_order}
        if isinstance(base_state, dict):
            s = []
            for k, v in base_state.items():
                s.extend(v)
            base_state = s
        if self.add_predictions_to_state:
            if not isinstance(base_state, dict):
                base_state = {"base_observation": base_state}
            for i in range(self.forecast_horizon - 1):
                base_state[f"observation_{i+1}"] = [action[i+1]]
        else:
            base_state = {"base_observation": base_state}

        return base_state

    def _adapt_observation_space(self, observation_space):
        """
        Adapt the observation space by adding the predictions from the privious timestep to the state
        """
        new_observation_space = dict()
        for i in range(self.forecast_horizon - 1):
            if isinstance(self.original_action_space, gym.spaces.Box):
                n_action_dims = self.actiondim
            else:
                n_action_dims = 1
            new_observation_space[f"observation_{i+1}"] = spaces.Box(
                low=0,
                high=np.inf,
                shape=(n_action_dims,),
            )

        if isinstance(observation_space, gym.spaces.Box):
            new_observation_space["base_observation"] = observation_space
        elif isinstance(observation_space, spaces.Dict):
            new_observation_space.update({
                k: v for k, v in observation_space.items()
            })
        return spaces.Dict(new_observation_space)

    def reset(self, **kwargs):
        obs, info =self.env.reset(**kwargs)
        if self.add_predictions_to_state:
            if not isinstance(obs, dict):
                obs = {"base_observation": obs}
            for i in range(self.forecast_horizon - 1):
                obs[f"observation_{i+1}"] = [0 for _ in range(self.actiondim)]
        else:
            obs = {"base_observation": obs}

        # also reset the old prediction set
        self.old_prediction_set = deque([None for _ in range(self.forecast_horizon - 1)], maxlen=self.forecast_horizon - 1)

        return obs, info


    def _adapt_action_space(self, action_space: gym.Space) -> Tuple[gym.Space, gym.Space]:
        """
        Adapt the action space to accommodate predictions over multiple timesteps.

        For discrete action spaces, returns a MultiDiscrete space with n dimensions,
        where n is the prediction horizon. Each dimension has the same number of
        possible actions as the original space.

        For continuous (Box) action spaces, returns a Box space with dimensions
        expanded by the prediction horizon, maintaining the original bounds.

        Args:
            action_space (gym.Space): Original action space from the environment (can be discrete or continuous)

        Returns:
            tuple: (adapted_space, original_space) where adapted_space is the new
                  action space and original_space is unchanged

        Raises:
            ValueError: If the action space type is not supported
        """
        if isinstance(action_space, gym.spaces.Discrete):
            return gym.spaces.MultiDiscrete([action_space.n] * self.forecast_horizon), action_space

        elif isinstance(action_space, gym.spaces.Box):
            return gym.spaces.Box(
                low=np.tile(action_space.low, self.forecast_horizon),
                high=np.tile(action_space.high, self.forecast_horizon),
                dtype=action_space.dtype
            ), action_space

        else:
            raise ValueError(f"Unsupported action space type: {type(action_space)}")

    def _get_prediction_reward_continuous(self, actions: List[float]) -> Tuple[DictType[int, float], DictType[int, bool]]:
        """
        Calculates the reward for the prediction of the previous actions

        Let:
        - P[i] be the i-th element of `self.old_prediction_set`, representing the prediction history.
        - A[0] be the first action from the `actions` list.
        - prediction_penalty be the base penalty value for incorrect predictions.
        - penalty_decay be the decay factor applied to penalties based on the index.
        - R[i+1] be the reward or penalty for the prediction at index i+1.
        """
        predictions = {}
        prediction_rewards = {}
        # we first split the actions into batches dependant on the action space of the original env to split it into the different timesteps
        actions_splitted = actions.reshape(self.forecast_horizon, self.env.action_space.shape[0])

        for index in range(len(self.old_prediction_set)):
            if self.old_prediction_set[index] is None:
                continue
            else:
                # action[0] are now the actions that are set in the env and therefore the target for the previous predictions
                # in the continous case we now calculate the euclidean distance between the predicted action and the true action
                euclidean_distance = np.linalg.norm(actions_splitted[0] - self.old_prediction_set[index][index+1])
                error = np.abs((actions_splitted[0] - self.old_prediction_set[index][index+1]))
                predictions[index+1] = error
                prediction_rewards[index+1] = euclidean_distance * self.forecasting_penalty * (self.forecasting_penalty_decay ** index)

        self.old_prediction_set.appendleft(actions_splitted) # add the new actions to the old prediction set

        return prediction_rewards, predictions

    def _get_prediction_reward(self, actions: List[int]) -> Tuple[DictType[int, float], DictType[int, bool]]:
        """
        Calculates the reward for the prediction of the previous actions

        Let:
        - P[i] be the i-th element of `self.old_prediction_set`, representing the prediction history.
        - A[0] be the first action from the `actions` list.
        - prediction_penalty be the base penalty value for incorrect predictions.
        - penalty_decay be the decay factor applied to penalties based on the index.
        - R[i+1] be the reward or penalty for the prediction at index i+1.

        The reward for prediction index i+1 (R[i+1]) is calculated as follows:

        R[i+1] =
        - 0, if P[i][i+1] == A[0] (i.e., the prediction was correct)
        - prediction_penalty * (penalty_decay^i), if P[i][i+1] != A[0] (i.e., the prediction was incorrect)

        In other words:
        - Correct predictions result in no penalty (reward = 0).
        - Incorrect predictions incur a penalty that decays exponentially with the index i.

        Args:
            actions (List[int]): The list of actions that were predicted with len = sequence_length

        Returns:
            Tuple[Dict[int, float], Dict[int, bool]]: The reward for the prediction and the predictions
        """
        predictions = {}
        prediction_rewards = {}
        for index in range(len(self.old_prediction_set)):
            if self.old_prediction_set[index] is None:
                continue
            else:
                # actions[0] is the true action that is set in the env and therefore the target for the previous predictions
                # the first action in the old_prediciton set is the set action i.e. we increment by 1 to go directly to the forecasted action
                if self.old_prediction_set[index][index+1] == actions[0]:
                    predictions[index+1] = True # Incement by one to indicate forecasted action
                    prediction_rewards[index+1] = 0
                else:
                    predictions[index+1] = False
                    prediction_rewards[index+1] = self.forecasting_penalty * (self.forecasting_penalty_decay ** index)

        # add the current prediction to the old prediction set
        self.old_prediction_set.appendleft(actions)

        return prediction_rewards, predictions

    def _set_log_prob(self, log_prob: torch.Tensor):
        log_prob = log_prob.detach().cpu().numpy()
        self.log_prob_buffer = log_prob

    def set_step_counter(self, step_counter: int):
        self.step_counter = step_counter
