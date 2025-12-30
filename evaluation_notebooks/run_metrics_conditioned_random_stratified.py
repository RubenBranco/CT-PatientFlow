# %%
import pickle
from pathlib import Path
from copy import deepcopy
from typing import List, Tuple
import multiprocessing as mp


import numpy as np
from numpy.typing import NDArray
import torch
from lightning.pytorch import (
    seed_everything,
)
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from ct_patientflow.data import BrainteaserDataModule
from ct_patientflow.metrics import PrognosisMetric


if __name__ == "__main__":
    # %%
    SEED = 42
    seed_everything(SEED)

    # %%
    real_ds_legacy = BrainteaserDataModule(SEED, 32, Path().resolve().parent / "data")
    real_ds_legacy.setup("fit")

    # %%
    num_steps_real_ds = np.zeros(5, dtype=int)

    for i in range(5):
        _train_ds = real_ds_legacy.df_to_endpoint_tensor_dataset(
            real_ds_legacy.sample_to_df(
                real_ds_legacy.train_dataset[:][0].cpu(),
                real_ds_legacy.train_dataset[:][1].cpu(),
                real_ds_legacy.train_dataset[:][-1].cpu(),
                transform_categorical=False,
                transform_continuous=False,
            ),
            180,
            i + 1,
            scale_time_delta=True,
        )
        num_steps_real_ds[i] = 1024 * (len(_train_ds) // 64)

    # %%
    NUM_SAMPLES_PROGRESSION = torch.LongTensor(
        [1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000]
    )

    # %%
    NUM_RUNS_PER_EXAMPLE_SIZE = 20

    # %%
    GEN_DFS_PATH = Path("/mnt/") / "ssd2" / "CT_PATIENTFLOW_GENS"

    # %%
    def process_endpoint_conditioned_synthetic_data(
        endpoint: int,
        real_ds_legacy: BrainteaserDataModule,
        num_example_progression: List[int],
        num_steps_real_ds: NDArray[np.int_],
        num_runs_per_example_size: int = 1,
    ) -> Tuple[NDArray[np.float32], int]:
        """
        Process all dataframes for a single endpoint.

        Parameters:
        -----------
        endpoint : int
            The endpoint number to process
        real_ds : object
            Dataset object containing methods and test dataset

        Returns:
        --------
        tuple
            (metrics_array, success_array) for this endpoint
        """
        seed_everything(SEED)
        metrics_array = np.zeros(
            (len(num_example_progression), num_runs_per_example_size), dtype=np.float32
        )

        test_ds = real_ds_legacy.df_to_endpoint_tensor_dataset(
            real_ds_legacy.sample_to_df(
                real_ds_legacy.test_dataset[:][0].cpu(),
                real_ds_legacy.test_dataset[:][1].cpu(),
                real_ds_legacy.test_dataset[:][2].cpu(),
                transform_categorical=False,
                transform_continuous=False,
            ),
            180,
            endpoint,
            scale_time_delta=True,
        )

        with tqdm(
            total=len(num_example_progression),
            desc=f"Endpoint {endpoint}",
            position=endpoint - 1,
            leave=True,
        ) as pbar:
            for i, num_examples in enumerate(num_example_progression):
                with open(
                    GEN_DFS_PATH / "CONDITONED_RANDOM_STRATIFIED" / f"CONDITIONED_NUM_EXAMPLES={num_examples}.pkl",
                    "rb",
                ) as f:
                    dfs = pickle.load(f)

                for j, gen_df in enumerate(dfs):
                    (
                        synthetic_static_tensor,
                        synthetic_temporal_tensor,
                        synthetic_seq_lengths_tensor,
                    ) = real_ds_legacy.patient_dfs_to_tensors(
                        real_ds_legacy.encode_features(
                            gen_df.copy(),
                            reassign_seq_lengths_weights=True,
                            requires_median_delta_calc=False,
                        ),
                    )

                    synthetic_temporal_tensor[:, 0, -1] = 0.0

                    train_ds = real_ds_legacy.df_to_endpoint_tensor_dataset(
                        real_ds_legacy.sample_to_df(
                            synthetic_static_tensor,
                            synthetic_temporal_tensor,
                            synthetic_seq_lengths_tensor,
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
                        max_steps=num_steps_real_ds[endpoint - 1],
                        batch_size=int(min(max(64, num_examples // 50), 1024)),
                    )
                    metrics_array[i, j] = p_metric
                    avg = np.mean(metrics_array[i, :j + 1]) if j > 0 else metrics_array[i, j]
                    pbar.set_postfix_str(
                        f"Computing prognosis metric for {num_examples} examples, run {j + 1}/{len(dfs)} (avg. {avg:.2f})"
                    )
                pbar.update(1)

        return metrics_array, endpoint

    # %%
    prognostic_metrics_conditioned = np.zeros(
        (5, len(NUM_SAMPLES_PROGRESSION), NUM_RUNS_PER_EXAMPLE_SIZE), dtype=np.float32
    )
    parallel = Parallel(n_jobs=3, verbose=1)

    results = parallel(
        delayed(process_endpoint_conditioned_synthetic_data)(
            endpoint,
            deepcopy(real_ds_legacy),
            deepcopy(NUM_SAMPLES_PROGRESSION),
            deepcopy(num_steps_real_ds),
            NUM_RUNS_PER_EXAMPLE_SIZE,
        )
        for endpoint in range(1, 6)
    )
    for metrics, endpoint in results:
        prognostic_metrics_conditioned[endpoint - 1] = metrics

    # %%
    with open("prognostic_metrics_conditioned_random_stratified.pkl", "wb") as f:
        pickle.dump(prognostic_metrics_conditioned, f)
