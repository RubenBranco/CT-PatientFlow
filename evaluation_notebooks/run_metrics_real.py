# %%
import pickle
from pathlib import Path
from functools import partial
import multiprocessing as mp

import numpy as np
from lightning.pytorch import (
    seed_everything,
)
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from ct_patientflow.data import BrainteaserDataModuleWithEvents
from ct_patientflow.metrics import PrognosisMetric


if __name__ == "__main__":
    # %%
    SEED = 42
    seed_everything(SEED)

    # %%
    real_ds = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        Path().resolve().parent / "data",
        include_events=False,
        split_by_events=False,
    )
    real_ds.setup("fit")

    # %%
    def process_endpoint_real_data(endpoint, real_ds, num_runs=20):
        """
        Process all runs for a single endpoint.

        Parameters:
        -----------
        endpoint : int
            The endpoint number to process
        real_ds : object
            Dataset object containing train and test datasets
        num_runs : int, default=20
            Number of metric runs to perform for this endpoint

        Returns:
        --------
        list
            List of metrics for this endpoint
        """
        seed_everything(SEED)
        metrics = []

        with tqdm(
            total=num_runs, desc=f"Endpoint {endpoint}", position=endpoint - 1, leave=True
        ) as pbar:
            for i in range(num_runs):
                test_ds = real_ds.df_to_endpoint_tensor_dataset(
                    real_ds.sample_to_df(
                        real_ds.test_dataset[:][0].cpu(),
                        real_ds.test_dataset[:][1].cpu(),
                        real_ds.test_dataset[:][-1].cpu(),
                        transform_categorical=False,
                        transform_continuous=False,
                    ),
                    180,
                    endpoint,
                    scale_time_delta=True,
                )

                train_ds = real_ds.df_to_endpoint_tensor_dataset(
                    real_ds.sample_to_df(
                        real_ds.train_dataset[:][0].cpu(),
                        real_ds.train_dataset[:][1].cpu(),
                        real_ds.train_dataset[:][-1].cpu(),
                        transform_categorical=False,
                        transform_continuous=False,
                    ),
                    180,
                    endpoint,
                    scale_time_delta=True,
                )

                p_metric = PrognosisMetric.compute(
                    train_ds,
                    test_ds,
                    enable_progress_bar=False,
                    data_loader_num_workers=mp.cpu_count() // 5,
                    data_loader_context="fork",
                )
                metrics.append(p_metric)

                # Only print dataset stats on the first run for this endpoint
                if i == 0:
                    print(
                        f"\n[C{endpoint}] Train Positive Percentage: {train_ds[:][3].sum() / len(train_ds)}"
                    )
                    print(f"[C{endpoint}] Train Dataset Size: {len(train_ds)}")
                    print(
                        f"[C{endpoint}] Train Mean Timesteps: {train_ds[:][2].float().mean().item()}"
                    )
                    print(
                        f"[C{endpoint}] Test Positive Percentage: {test_ds[:][3].sum() / len(test_ds)}"
                    )
                    print(f"[C{endpoint}] Test Dataset Size: {len(test_ds)}")
                    print(
                        f"[C{endpoint}] Test Mean Timesteps: {test_ds[:][2].float().mean().item()}"
                    )
                    print()

                # Update progress bar
                pbar.update(1)

        return metrics, endpoint

    # %%
    NUM_REAL_METRIC_RUNS = 20

    parallel = Parallel(n_jobs=5, verbose=1)
    process_func = partial(process_endpoint_real_data, num_runs=NUM_REAL_METRIC_RUNS)
    results = parallel(delayed(process_func)(endpoint, real_ds) for endpoint in range(1, 6))

    real_prognostic_metrics = {endpoint: metrics for metrics, endpoint in results}

    # %%
    with open("real_prognostic_metrics.pkl", "wb") as f:
        pickle.dump(real_prognostic_metrics, f)

    # %%
    for endpoint in range(1, 6):
        print(f"[C{endpoint}] Metric Scores: {real_prognostic_metrics[endpoint]}")
        print(f"[C{endpoint}] Min: {np.min(real_prognostic_metrics[endpoint])}")
        print(
            f"[C{endpoint}] 25th percentile: {np.percentile(real_prognostic_metrics[endpoint], 25)}"
        )
        print(f"[C{endpoint}] Median: {np.median(real_prognostic_metrics[endpoint])}")
        print(
            f"[C{endpoint}] 75th percentile: {np.percentile(real_prognostic_metrics[endpoint], 75)}"
        )
        print(f"[C{endpoint}] Max: {np.max(real_prognostic_metrics[endpoint])}")
        print(f"[C{endpoint}] Mean: {np.mean(real_prognostic_metrics[endpoint])}")
        print(f"[C{endpoint}] Std: {np.std(real_prognostic_metrics[endpoint])}")
        print()
