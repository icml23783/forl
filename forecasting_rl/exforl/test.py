import os
import json
import argparse
import sys
import logging
from typing import List, Tuple

from tqdm import tqdm

# ensure project root is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting_rl.forl.utils import setup_logging
from train import test_agent, TESTING_SEED
from common.utils import resolve_group_name_dirs

logger = logging.getLogger('training')


def run_test_agent(experiment_dir: str, args: argparse.Namespace) -> Tuple[str, bool, str]:
    """Run test_agent for a single experiment directory.

    Args:
        experiment_dir: Path to the experiment directory containing config and model.
        args: Parsed command-line arguments.

    Returns:
        Tuple of (experiment_dir, success, error_message).
    """
    try:
        # --- load config ---
        config_path = os.path.join(experiment_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file not found in {experiment_dir}")
        with open(config_path, "r") as f:
            config = json.load(f)

        # --- logging ---
        test_logger = setup_logging(experiment_dir, test=True)
        test_logger.info(f"Starting test for experiment at {experiment_dir}")

        # --- check model ---
        model_path = os.path.join(experiment_dir, "final.zip")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # check predictor path
        predictor_path = os.path.join(experiment_dir, "current_predictor.pkl")
        if not os.path.isfile(predictor_path):
            raise FileNotFoundError(f"Predictor file not found: {predictor_path}")

        # --- rebuild all_configs ---
        all_configs = {f"all_configs/{k}": v for k, v in config.items()}
        all_configs["all_configs/glosa_active"] = args.force_glosa
        all_configs["all_configs/glosa_type"] = "classic"

        # --- call test_agent from train.py ---
        test_agent(
            env_id=config["env_id"],
            model_path=model_path,
            predictor_path=predictor_path,
            num_episodes=args.num_episodes,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=test_logger,
            forecast_horizon=config["forecast_horizon"],
            add_predictions_to_state=config["add_predictions_to_state"],
            predictor_device=args.predictor_device,
            predictor_addpredictions_to_state=config.get("predictor_addpredictions_to_state", False),
            glosa_active=args.glosa_active,
            kwargs=all_configs,
            all_configs=all_configs,
        )
        return (experiment_dir, True, None)
    except Exception as e:
        return (experiment_dir, False, str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a trained agent using train.py's test_agent.")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=False,
        default=None,
        help="Path to the training experiment directory.",
    )
    parser.add_argument("--base_path", type=str, required=False, default=None, help="Base directory for multiple runs.")
    parser.add_argument("--group_name", type=str, required=False, default=None, help="Group name for runs.")
    parser.add_argument("--num_episodes", type=int, default=100, help="Number of episodes to test.")
    parser.add_argument("--max_processes", type=int, default=1, help="Max parallel processes.")
    parser.add_argument("--force_glosa", type=bool, default=False, help="Force GLOSA active.")
    parser.add_argument("--predictor_device", type=str, default="cpu")
    parser.add_argument("--glosa_active", type=bool, default=True, help="Force GLOSA active.")

    args = parser.parse_args()

    # resolve dirs (can be one or many)
    dirs = resolve_group_name_dirs(args)
    print(f"Running test_agent for {len(dirs)} directories with {args.max_processes} processes")

    # run tests
    if args.max_processes == 1 or len(dirs) == 1:
        results = [run_test_agent(d, args) for d in tqdm(dirs)]
    else:
        import multiprocessing

        with multiprocessing.Pool(processes=args.max_processes) as pool:
            results = pool.starmap(run_test_agent, [(d, args) for d in dirs])

    # collect results
    failed_runs = [d for d, success, err in results if not success]
    for d, success, err in results:
        if success:
            print(f"Successfully tested {d}")
        else:
            print(f"Failed for {d}: {err}")

    print(f"Summary: {len(failed_runs)} failed out of {len(dirs)}")
    if failed_runs:
        print("Failed runs:", failed_runs)
