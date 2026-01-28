import os
import json
import argparse
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting_rl.forl.utils import setup_logging
from terl.train import test_agent, TESTING_SEED
from common.utils import resolve_group_name_dirs


def run_test_agent(experiment_dir, args):
    try:
        # Load saved config
        config_path = os.path.join(experiment_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file not found in {experiment_dir}")
        with open(config_path, "r") as f:
            config = json.load(f)

        # Initialize logging
        logger = setup_logging(experiment_dir)
        logger.info(f"Starting TERL test for experiment at {experiment_dir}")

        # Construct model path
        model_path = os.path.join(experiment_dir, "final.zip")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Invoke TERL test_agent from train.py
        test_agent(
            env_id=config["env_id"],
            model_path=model_path,
            num_episodes=args.num_episodes,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            alpha=config["alpha"],
            terl_device=config.get("terl_device", "cpu"),
            terl_predictor_lr=config.get("terl_predictor_lr", 1e-4),
            terl_batch_size=config.get("terl_batch_size", 32),
            terl_update_every=config.get("terl_update_every", 1000),
            terl_grad_steps=config.get("terl_grad_steps", 8),
        )
        return (experiment_dir, True, None)
    except Exception as e:
        return (experiment_dir, False, str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained TERL agents using train.py's test_agent.")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=False,
        default=None,
        help="Path to the training experiment directory.",
    )
    parser.add_argument(
        "--base_path",
        type=str,
        required=False,
        default=None,
        help="Path to the base directory containing TERL experiments.",
    )
    parser.add_argument(
        "--group_name",
        type=str,
        required=False,
        default=None,
        help='Group name.',
    )
    parser.add_argument(
        "--num_episodes", type=int, default=100, help="Number of episodes to test per model."
    )
    parser.add_argument(
        "--max_processes",
        type=int,
        required=False,
        default=8,
        help="Maximum number of processes to use (parallel testing).",
    )
    args = parser.parse_args()

    dirs = resolve_group_name_dirs(args)
    print(f"Running TERL test_agent for {len(dirs)} directories with {args.max_processes} processes")

    # Sequential or parallel execution
    if args.max_processes == 1 or len(dirs) == 1:
        results = [run_test_agent(d, args) for d in dirs]
    else:
        import multiprocessing

        with multiprocessing.Pool(processes=args.max_processes) as pool:
            results = pool.starmap(run_test_agent, [(d, args) for d in dirs])

    # Collect failures
    failed_runs = [d for d, success, err in results if not success]
    for d, success, err in results:
        if not success:
            print(f"Failed to run test_agent for {d}: {err}")
        else:
            print(f"Successfully ran test_agent for {d}")

    print(f"Summary: {len(failed_runs)} failed out of {len(dirs)}")
    if failed_runs:
        print("Failed runs:", failed_runs)