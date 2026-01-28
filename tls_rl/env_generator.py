import os
import sys
import shutil
from tls_rl.utilss.utils_ import read_config_file, create_experiment_name, setup_sumo_dir, add_scenario_configs
from tls_rl.utilss.tl import get_tl_infos
from tls_rl.SUMO_gym.environment import SumoPhaseTlEnv, VehiclesBehaveAsGlosaWrapper
from tls_rl.utilss.environment import create_environment
from gymnasium.wrappers import FlattenObservation

class TlsEnvGenerator():
    def __init__(
        self, 
        base_path: str, 
        flatten_observations: bool = False,
        seed: int = 42
    ):
        self.flatten_observations = flatten_observations
        self.config = read_config_file(os.path.join("tls_rl", "configs", "train.ini"))
        self.observation_type = self.config.get('RL-Training', 'observation_type')
        self._merge_observation_config()
        self.config = add_scenario_configs(self.config)
        self.experiment_name = create_experiment_name(self.config)
        self.base_path = base_path
        self._prepare_experiment_dir()
        self.sumo_path = setup_sumo_dir(
            self.config, self.experiment_name, base_path=self.base_path
        )
        self.traffic_light = self._get_traffic_light_info()
        self.seed = seed
        
    def _prepare_experiment_dir(self):
        experiment_base = os.path.join(self.base_path, self.experiment_name)
        if os.path.exists(experiment_base):
            shutil.rmtree(experiment_base)
        os.makedirs(experiment_base, exist_ok=True)

        shutil.copy(
            os.path.join("tls_rl", "configs", "train.ini"),
            os.path.join(experiment_base, 'train_config.ini')
        )
        shutil.copy(
            os.path.join("tls_rl", "configs", f"{self.observation_type}_configs.ini"),
            os.path.join(experiment_base, f"{self.observation_type}_configs.ini")
        )
    
    def _merge_observation_config(self):
        pre_path = self.config.get('pre-training', 'path')
        if pre_path and pre_path.lower() != 'none':
            pre_dir = os.path.dirname(pre_path)
            obs_cfg = os.path.join(pre_dir, f"{self.observation_type}_configs.ini")
        else:
            obs_cfg = os.path.join("tls_rl", "configs", f"{self.observation_type}_configs.ini")

        observation_config = read_config_file(obs_cfg)
        self.config._sections.update(observation_config._sections)
    
    def _get_traffic_light_info(self):
        tl_phases, tl_indexes = get_tl_infos(
            self.sumo_path, tls_id='J2'
        )
        return {'J2': {
            'phases': tl_phases,
            'indexes': tl_indexes
        }}
    
    def _create_env(self, rank: int=0):
        sumo_path_rank = f'{self.sumo_path}_{rank}'
        os.makedirs(sumo_path_rank, exist_ok=True)
        for filename in os.listdir(self.sumo_path):
            if not filename.startswith('.'):
                src_file = os.path.join(self.sumo_path, filename)
                dst_file = os.path.join(sumo_path_rank, filename)
                shutil.copy(src_file, dst_file)
        env = SumoPhaseTlEnv(
            config=self.config,
            traffic_light=self.traffic_light,
            sumo_path=sumo_path_rank,
            env_num=rank,
            evaluator=None,
            benchmark_reward=None,
        )
        env.reset(seed=self.seed+rank)
        env.action_space.seed(self.seed+rank)
        env.observation_space.seed(self.seed+rank)
        if self.flatten_observations:
            env = FlattenObservation(env)
        return env
    
    def return_env(self):
        return self.env       


if __name__ == "__main__":
    glosa_active = True
    tls_generator = TlsEnvGenerator(base_path='generated_environments', flatten_observations=True)
    env = tls_generator._create_env()
    if glosa_active:
        env = VehiclesBehaveAsGlosaWrapper(env, glosa_type="classic")