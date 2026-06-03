import logging
import os
import re
import flwr as fl
import numpy as np
import time
import atexit
from popper.util import format_conf_matrix
from popper.util import Settings, Stats, load_kbpath
from popper.tester import Tester
from popper.core import Literal
from popper.loop import decide_outcome, calc_score

logging.basicConfig(level=logging.DEBUG)
log = logging.getLogger(__name__)


OUTCOME_ENCODING = {"all": 1, "some": 2, "none": 3}
CLIENT_ID = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

#DATASET_PATH = os.path.join(BASE_DIR, "datasets", "bc_popper_client_3")

DATASET_PATH = os.path.join(BASE_DIR, "datasets", "zendo1_part3")
#DATASET_PATH = os.path.join(BASE_DIR, "datasets", "trains_part3")
#DATASET_PATH = os.path.join(BASE_DIR, "datasets", "synthesis-sorted_part3")
#DATASET_PATH = os.path.join(BASE_DIR, "non-iid-data", "iggp-rps_noniid_part3")


#DATASET_PATH = os.path.join(BASE_DIR, "non-iid-data", "trains_noniid_part3")

bk_file, ex_file, bias_file = load_kbpath(DATASET_PATH)
settings = Settings(bias_file, ex_file, bk_file)
tester = Tester(settings)
stats = Stats(log_best_programs=settings.info)
settings.num_pos, settings.num_neg = len(tester.pos), len(tester.neg)


   

def transform_rule_to_tester_format(rule_str):
    head_body = rule_str.split(":-")
    if len(head_body) != 2:
        raise ValueError(f"Invalid rule format: {rule_str}")

    head_str = head_body[0].strip()
    body_str = head_body[1].strip()

    body_literals = re.findall(r'\w+\(.*?\)', body_str)

    head = Literal.from_string(head_str)
    body = tuple(Literal.from_string(lit) for lit in body_literals)

    return (head, body)


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, tester, stats):
        self.tester = tester
        self.stats = stats
        self.current_rules = []
        self.num_evaluations = 0
        self.total_eval_wall = 0.0
        self.total_eval_cpu = 0.0

    def get_parameters(self, config):
        return [np.array([], dtype=np.int64)]

    def set_parameters(self, parameters):
        if not parameters or len(parameters) == 0 or parameters[0].size == 0:
            self.current_rules = []
            return

        arr = parameters[0]
        if arr.dtype.kind not in ["U", "S", "O"]:
            self.current_rules = []
            return

        received_rules = arr.tolist()
        parsed = [transform_rule_to_tester_format(r) for r in received_rules]
        self.current_rules = [p for p in parsed if p is not None]
        
    def print_client_summary(self):
        print("\n========== CLIENT SUMMARY ==========", flush=True)
        print(f"Client ID              : {CLIENT_ID}", flush=True)
        print(f"Local examples         : {settings.num_pos + settings.num_neg}", flush=True)
        print(f"Pos examples           : {settings.num_pos}", flush=True)
        print(f"Neg examples           : {settings.num_neg}", flush=True)
        print(f"Number of evaluations  : {self.num_evaluations}", flush=True)
        print(f"Total local eval wall  : {self.total_eval_wall:.4f}s", flush=True)
        print(f"Total local eval CPU   : {self.total_eval_cpu:.4f}s", flush=True)

        if self.num_evaluations > 0:
            print(
                f"Avg local eval wall    : {self.total_eval_wall / self.num_evaluations:.4f}s",
                flush=True
                )
            print(
                    f"Avg local eval CPU     : {self.total_eval_cpu / self.num_evaluations:.4f}s",
                    flush=True
                ) 
    def fit(self, parameters, config):
        round_id = config.get("round", -1)
        print(f"\nCLIENT {CLIENT_ID} — ROUND {round_id}")

        self.set_parameters(parameters)

        if not self.current_rules:
            payload = np.array(
                [OUTCOME_ENCODING["none"], OUTCOME_ENCODING["none"], 0],
                dtype=np.int64,
            )
            return [payload], 1, {}

        eval_wall_start = time.perf_counter()
        eval_cpu_start = time.process_time()

        cm = self.tester.test(self.current_rules)

        eval_wall = time.perf_counter() - eval_wall_start
        eval_cpu = time.process_time() - eval_cpu_start

        self.num_evaluations += 1
        self.total_eval_wall += eval_wall
        self.total_eval_cpu += eval_cpu
        print(f"Local eval time: wall={eval_wall:.4f}s cpu={eval_cpu:.4f}s")
        tp, fn, tn, fp = cm

        print(f"Local Result: TP={tp} FN={fn} TN={tn} FP={fp}")

        eps_plus, eps_minus = decide_outcome(cm)
        score = calc_score(cm)

        print(f"Feedback: e+={eps_plus}, e-={eps_minus}, score={score}")
        print(format_conf_matrix(cm))

        payload = np.array(
            [
                OUTCOME_ENCODING[str(eps_plus).lower()],
                OUTCOME_ENCODING[str(eps_minus).lower()],
                int(score),
            ],
            dtype=np.int64,
        )
        return [payload], 1, {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)

        if not self.current_rules:
            return 1.0, 0, {"accuracy": 0.0}

        cm = self.tester.test(self.current_rules)
        tp, fn, tn, fp = cm
        total = tp + fn + tn + fp
        accuracy = (tp + tn) / total if total > 0 else 0.0

        return float(1 - accuracy), total, {"accuracy": float(accuracy)}


client = FlowerClient(tester, stats)

atexit.register(client.print_client_summary)

fl.client.start_client(
    server_address="localhost:8080",
    client=client.to_client(),
)