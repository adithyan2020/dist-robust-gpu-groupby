from __future__ import annotations

import argparse
import numpy as np

from coevolution.dispatcher import MLRuntimeDispatcher
from coevolution.distributions import default_adversarial_suite, generate_workload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML Runtime Dispatcher")
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()

    dispatcher = MLRuntimeDispatcher()
    X, y = dispatcher.build_training_dataset(num_workloads=args.samples, num_rows=10000)
    train_acc = dispatcher.fit(X, y)
    print(f"Trained ML Runtime Dispatcher on {len(X)} workloads (train accuracy={train_acc:.4f})")

    overheads = []
    for spec in default_adversarial_suite():
        keys, _ = generate_workload(spec, num_rows=25000)
        chosen, ms = dispatcher.dispatch(keys)
        overheads.append(ms)
        print(f"  {spec.name:22s} -> {chosen.family:20s} (dispatch={ms:.3f} ms)")
    print(f"Median dispatch overhead: {float(np.median(overheads)):.3f} ms")


if __name__ == "__main__":
    main()
