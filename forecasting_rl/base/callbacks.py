import wandb
from stable_baselines3.common.callbacks import BaseCallback

class EpisodicRewardLogger(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
    
    def _on_step(self) -> bool:
        # info is stored per environment
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep_rew = info["episode"]["r"]
                ep_len = info["episode"]["l"]
                if self.verbose > 0:
                    print(f"Episode reward: {ep_rew:.2f}, length: {ep_len}")
                if wandb.run is not None:
                    wandb.log({
                        "episodic_reward": ep_rew,
                        "episodic_length": ep_len,
                        "timesteps": self.num_timesteps
                    })
        return True