import argparse
import os

import flwr as fl
import numpy as np

from flwr.common import parameters_to_ndarrays
from flwr.common.logger import log
from flwr.server.strategy.fedpopper import FedPopper
from logging import DEBUG

from popper.asp import ClingoGrounder, ClingoSolver
from popper.constrain import Constrain
from popper.core import Clause
from popper.federatedtester import FederatedTester
from popper.util import Settings, Stats, load_kbpath


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the FedPopper Flower server."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help=(
            "Path to the server dataset. It can be relative to the "
            "fedpopper directory or absolute. "
            "Example: datasets/zendo1"
        ),
    )

    parser.add_argument(
        "--clients",
        type=int,
        required=True,
        help="Number of federated clients expected by the server.",
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=35000,
        help="Maximum number of Flower rounds. Default: 35000.",
    )

    parser.add_argument(
        "--address",
        type=str,
        default="0.0.0.0:8080",
        help="Flower server address. Default: 0.0.0.0:8080.",
    )

    return parser.parse_args()


def resolve_dataset_path(dataset_argument: str) -> str:
    if os.path.isabs(dataset_argument):
        dataset_path = dataset_argument
    else:
        dataset_path = os.path.join(BASE_DIR, dataset_argument)

    dataset_path = os.path.abspath(dataset_path)

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Server dataset directory not found: {dataset_path}"
        )

    return dataset_path


def print_final_solution(strategy: FedPopper) -> None:
    print("\n========== FINAL SOLUTION ==========")

    if strategy.solution_params:
        arrays = parameters_to_ndarrays(strategy.solution_params)

        if arrays and arrays[0].size > 0:
            print("Solution found:")

            for rule in arrays[0].tolist():
                print(f"  {rule}")
        else:
            print("Solution params empty.")

    elif strategy.best_hypothesis:
        print("No perfect solution — best hypothesis:")

        for rule in strategy.best_hypothesis:
            print(f"  {Clause.to_code(rule)}")

    else:
        print("No solution found.")


def main() -> None:
    args = parse_arguments()

    if args.clients < 1:
        raise ValueError(
            "The number of clients must be at least 1."
        )

    if args.rounds < 1:
        raise ValueError(
            "The number of rounds must be at least 1."
        )

    dataset_path = resolve_dataset_path(args.dataset)

    print("========== FEDPOPPER SERVER ==========", flush=True)
    print(f"Dataset           : {dataset_path}", flush=True)
    print(f"Number of clients : {args.clients}", flush=True)
    print(f"Maximum rounds    : {args.rounds}", flush=True)
    print(f"Server address    : {args.address}", flush=True)

    _, _, bias_file = load_kbpath(dataset_path)

    settings = Settings(
        bias_file,
        None,
        None,
    )

    tester = FederatedTester(settings)
    stats = Stats(log_best_programs=settings.info)
    solver = ClingoSolver(settings)
    grounder = ClingoGrounder()
    constrainer = Constrain()

    strategy = FedPopper(
        settings=settings,
        stats=stats,
        solver=solver,
        grounder=grounder,
        tester=tester,
        constrainer=constrainer,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.clients,
        min_available_clients=args.clients,
        min_evaluate_clients=args.clients,
        fit_metrics_aggregation_fn=None,
    )

    log(
        DEBUG,
        "Starting Flower server with FedPopper strategy.",
    )

    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(
            num_rounds=args.rounds,
        ),
        strategy=strategy,
    )

    strategy._print_performance_summary(force=True)

    log(
        DEBUG,
        "Flower server has stopped.",
    )

    print_final_solution(strategy)


if __name__ == "__main__":
    main()