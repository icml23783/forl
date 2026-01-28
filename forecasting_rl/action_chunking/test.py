"""
Standalone test runner for Action Chunking experiments.

Usage:
    python test.py --experiment_dir path/to/experiment --num_episodes 100
    python test.py --group_name my_experiment --base_path path/to/results --num_episodes 100
"""
import os
import json
import argparse
import sys
from typing import List, Tuple

# Ensure project root is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from forecasting_rl.action_chunking.train import test_agent, setup_logging, TESTING_SEED


def resolve_experiment_dirs(args) -> List[str]:
    """
    Resolve directories to test based on provided arguments.
    Returns a list of experiment directories.
    """
    dirs = []
    
    if args.experiment_dir:
        # Single experiment directory provided
        if not os.path.isdir(args.experiment_dir):
            raise NotADirectoryError(f"Experiment directory not found: {args.experiment_dir}")
        dirs.append(args.experiment_dir)
    
    elif args.group_name and args.base_path:
        # Group name provided - find all matching directories
        if not os.path.isdir(args.base_path):
            raise NotADirectoryError(f"Base path not found: {args.base_path}")
        
        # Search for directories containing the group_name
        for root, dirnames, filenames in os.walk(args.base_path):
            if args.group_name in root:
                # Check if it's an actual experiment directory (has config.json)
                if 'config.json' in filenames:
                    dirs.append(root)
    
    elif args.base_path and not args.group_name:
        # Base path provided without group_name - test all experiments in base_path
        if not os.path.isdir(args.base_path):
            raise NotADirectoryError(f"Base path not found: {args.base_path}")
        
        for root, dirnames, filenames in os.walk(args.base_path):
            if 'config.json' in filenames:
                dirs.append(root)
    
    else:
        raise ValueError("Must provide either --experiment_dir OR --base_path (optionally with --group_name)")
    
    return sorted(dirs)


def run_test_agent(experiment_dir: str, num_episodes: int, manipulate_state_fraction: float = 0.0) -> Tuple[str, bool, str]:
    """
    Run test_agent for a single experiment directory.
    
    Returns:
        Tuple of (experiment_dir, success, error_message)
    """
    try:
        # Load saved config
        config_path = os.path.join(experiment_dir, 'config.json')
        if not os.path.isfile(config_path):
            return (experiment_dir, False, f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Initialize logging
        logger = setup_logging(experiment_dir, test=True)
        logger.info(f"Starting test for experiment at {experiment_dir}")
        
        # Construct model path - try both possible names
        model_path = os.path.join(experiment_dir, 'best_model.zip')
        if not os.path.isfile(model_path):
            model_path = os.path.join(experiment_dir, 'final.zip')
            if not os.path.isfile(model_path):
                # Try checkpoint directory
                checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
                if os.path.isdir(checkpoint_dir):
                    # Find the latest checkpoint
                    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.zip')]
                    if checkpoints:
                        checkpoints.sort()
                        model_path = os.path.join(checkpoint_dir, checkpoints[-1])
                    else:
                        return (experiment_dir, False, f"No model file found in {experiment_dir}")
                else:
                    return (experiment_dir, False, f"No model file found in {experiment_dir}")
        
        # Invoke test_agent from train.py
        test_agent(
            env_id=config['env_id'],
            model_path=model_path,
            num_episodes=num_episodes,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            chunk_size=config['chunk_size'],
            manipulate_state_fraction=manipulate_state_fraction,
        )
        
        return (experiment_dir, True, None)
    
    except Exception as e:
        return (experiment_dir, False, str(e))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test trained Action Chunking agents.")
    
    # Directory specification (mutually exclusive groups)
    parser.add_argument('--experiment_dir', type=str, default="action_chunking/training/tls/ppo_tls_chunk2_seed42",
                        help='Path to a single training experiment directory.')
    parser.add_argument('--base_path', type=str, default=None,
                        help='Base path to search for experiment directories.')
    parser.add_argument('--group_name', type=str, default=None,
                        help='Group name to filter experiments (used with --base_path).')
    
    # Testing parameters
    parser.add_argument('--num_episodes', type=int, default=100,
                        help='Number of episodes to test per experiment.')
    parser.add_argument('--max_processes', type=int, default=1,
                        help='Maximum number of parallel processes to use.')
    
    # Manipulation of the state
    parser.add_argument('--manipulate_state_fraction', type=float, required=False, default=0.0001,
                    help='Fraction of the state to manipulate.')
    
    args = parser.parse_args()
    
    # Resolve directories to test
    try:
        dirs = resolve_experiment_dirs(args)
    except Exception as e:
        print(f"Error resolving experiment directories: {e}")
        sys.exit(1)
    
    if not dirs:
        print("No experiment directories found!")
        sys.exit(1)
    
    print(f'Found {len(dirs)} experiment(s) to test with {args.max_processes} process(es)')
    for d in dirs:
        print(f"  - {d}")
    
    # Run tests sequentially or in parallel
    if args.max_processes == 1 or len(dirs) == 1:
        results = [run_test_agent(d, args.num_episodes, args.manipulate_state_fraction) for d in dirs]
    else:
        import multiprocessing
        with multiprocessing.Pool(processes=args.max_processes) as pool:
            results = pool.starmap(run_test_agent, [(d, args.num_episodes) for d in dirs])
    
    # Collect and report results
    successful_runs = [(d, err) for d, success, err in results if success]
    failed_runs = [(d, err) for d, success, err in results if not success]
    
    print("\n" + "="*80)
    print("TESTING SUMMARY")
    print("="*80)
    
    if successful_runs:
        print(f"\n✓ Successfully tested {len(successful_runs)} experiment(s):")
        for d, _ in successful_runs:
            print(f"  ✓ {d}")
    
    if failed_runs:
        print(f"\n✗ Failed to test {len(failed_runs)} experiment(s):")
        for d, err in failed_runs:
            print(f"  ✗ {d}")
            print(f"    Error: {err}")
    
    print(f"\nTotal: {len(successful_runs)}/{len(results)} succeeded")
    
    # Exit with error code if any tests failed
    sys.exit(0 if not failed_runs else 1)

