import argparse
import json
import random
import os, subprocess
from csv import DictWriter
import multiprocessing
import itertools
import sys

def add_main_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--config_path",
        type=str,
        default="/Users/aaronyan/Desktop/cph100a/coding/CPH100_25_release/project1/proj1_data/grid_search.json",
        help="Location of config file"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of processes to run in parallel"
    )

    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Location of experiment logs and results"
    )

    parser.add_argument(
        "--grid_search_results_path",
        default="/Users/aaronyan/Desktop/cph100a/coding/CPH100_25_release/project1/proj1_data/grid_results.csv",
        help="Where to save grid search results"
    )

    return parser

def get_experiment_list(config: dict) -> list[dict]:
    '''
    Parses an experiment config, and creates jobs. For flags that are expected to be a single item, 
    but the config contains a list, this will return one job for each item in the list.
    
    Args:
        config: experiment configuration dictionary from grid_search.json
        
    Example config:
    {
        "learning_rate": [0.001, 0.01],
        "batch_size": [64, 128],
        "regularization_lambda": [0, 0.1]
    }
    
    Returns:
        jobs: a list of dicts, each of which encapsulates one job.
        Example: [
            {"learning_rate": 0.001, "batch_size": 64, "regularization_lambda": 0},
            {"learning_rate": 0.001, "batch_size": 64, "regularization_lambda": 0.1},
            {"learning_rate": 0.001, "batch_size": 128, "regularization_lambda": 0},
            ...
        ]
    '''
    jobs = []

    hyper_list = list(config.keys())
    list_list_hyper = list(config.values())
    num_hyper = len(config)

    

    def construct_jobs_tree_recursion(hyper_list, list_list_hyper, num_hyper, depth_tracker, curr_dict=None):

        if curr_dict is None:
            curr_dict = {}

        if depth_tracker >= num_hyper:
            jobs.append(curr_dict.copy())
        else:
            for param in list_list_hyper[depth_tracker]:
                next_dict = curr_dict.copy()
                next_dict[hyper_list[depth_tracker]] = param
                construct_jobs_tree_recursion(hyper_list, list_list_hyper, num_hyper, depth_tracker+1, next_dict)
    
    construct_jobs_tree_recursion(hyper_list, list_list_hyper, num_hyper, 0)

    return jobs

def worker(args: argparse.Namespace, job_queue: multiprocessing.Queue, done_queue: multiprocessing.Queue):
    '''
    Worker thread for each worker. Consumes all jobs and pushes results to done_queue.
    :args - command line args
    :job_queue - queue of available jobs.
    :done_queue - queue where to push results.
    '''
    while not job_queue.empty():
        params = job_queue.get()
        if params is None:
            return
        done_queue.put(
            launch_experiment(args, params))

import sys, os, json, re, subprocess
from pathlib import Path

def launch_experiment(args: argparse.Namespace, experiment_config: dict) -> dict:
    '''
    Launch an experiment and direct logs and results to a unique filepath.
    (docstring unchanged)
    '''
    if not os.path.isdir(args.log_dir):
        os.makedirs(args.log_dir)

    # --- Build absolute path to main.py and set working dir to project root ---
    project_root = str(Path(__file__).resolve().parent)          # folder where dispatcher.py lives
    main_py = os.path.join(project_root, "main.py")              # absolute path to main.py

    # --- Build command using underscored flags to match your main.py ---
    cmd = [sys.executable, main_py]
    for k, v in experiment_config.items():
        cmd.append(f"--{k}")
        cmd.append(str(v))

    # --- Run and capture output ---
    proc = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    # --- Parse metrics from stdout with regex (minimal) ---
    metrics = {}
    # Try last JSON-looking dict in stdout
    try:
        m = list(re.finditer(r"\{.*?\}", stdout, flags=re.DOTALL))
        if m:
            last_obj = m[-1].group(0)
            parsed = json.loads(last_obj)
            if isinstance(parsed, dict):
                metrics.update(parsed)
    except Exception:
        pass

    # Fallback: key: number pairs (train_auc, val_auc, etc.)
    if not metrics:
        for key, val in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", stdout):
            if key.lower() in {"train_auc", "val_auc", "auc", "loss", "val_loss"}:
                try:
                    metrics[key] = float(val)
                except ValueError:
                    pass

    status = "ok" if proc.returncode == 0 else f"failed({proc.returncode})"
    tail = "\n".join((stdout or "").splitlines()[-20:])[:2000]
    if not metrics and stderr:
        tail += ("\n--- stderr ---\n" + stderr[:2000])

    return {
        **experiment_config,
        **metrics,
        "status": status,
        "stdout_tail": tail,
    }






def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser = add_main_args(parser)
    args = parser.parse_args()
    return args

def main(args: argparse.Namespace) -> list[dict]:
    print(args)
    config = json.load(open(args.config_path, "r"))
    print("Starting grid search with the following config:")
    print(json.dumps(config, indent=2))

    # TODO: From config, generate a list of experiments to run
    experiments = get_experiment_list(config)
    random.shuffle(experiments)

    job_queue = multiprocessing.Queue()
    done_queue = multiprocessing.Queue()

    for exper in experiments:
        job_queue.put(exper)

    print("Launching dispatcher with {} experiments and {} workers".format(len(experiments), args.num_workers))

    # TODO: Define worker fn to launch an experiment as a separate process.
    for _ in range(args.num_workers):
        multiprocessing.Process(target=worker, args=(args, job_queue, done_queue)).start()

    # Accumualte results into a list of dicts
    grid_search_results = []
    for _ in range(len(experiments)):
        grid_search_results.append(done_queue.get())

    keys = grid_search_results[0].keys()

    print("Saving results to {}".format(args.grid_search_results_path))

    writer = DictWriter(open(args.grid_search_results_path, 'w'), keys)
    writer.writeheader()
    writer.writerows(grid_search_results)

    print("Done")
    return grid_search_results

if __name__ == '__main__':
    __spec__ = None
    args = parse_args()
    main(args)