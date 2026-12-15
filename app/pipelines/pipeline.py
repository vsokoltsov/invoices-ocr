from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from pipefunc import PipeFunc, Pipeline
from torch.utils.data import DataLoader

from app.datasets.split import DatasetsSplit
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.preprocess import PreprocessResult
from app.pipelines.timing import StageTimings


@dataclass
class TrainingPipeline:
    """Compose model-specific steps into the shared training dependency graph.

    Attributes:
        random_seed: Seed used for document splitting.
        timings: Recorder shared by the graph and its evaluation step.
        preprocess: Step preparing records from source document partitions.
        dataloaders: Step constructing split loaders from prepared records.
        train: Model-specific training step; its signature defines dependencies.
        evaluate: Step evaluating the saved best checkpoint.
        publish: Step publishing evaluated artifacts and returning a model ID.
        split: Document split policy, shared by local and ClearML preparation.
        overfit: Stop after training without held-out evaluation or publication.
    """

    random_seed: int
    timings: StageTimings
    preprocess: Callable[[DatasetsSplit], PreprocessResult]
    dataloaders: Callable[[PreprocessResult], dict[str, DataLoader]]
    train: Callable[..., TrainingResult]
    evaluate: Callable[[TrainingResult, dict[str, DataLoader]], EvaluationResult]
    publish: Callable[[EvaluationResult], str]
    split: Callable[[pd.DataFrame, int], DatasetsSplit] = DatasetsSplit.create
    overfit: bool = False

    def run(self, df: pd.DataFrame) -> str:
        """Execute preparation, training, evaluation, and publication in order.

        Args:
            df: Validated source documents from prepared DocILE Parquet data.

        Returns:
            Registered model ID, or checkpoint path for a memorization run.

        Step failures propagate with PipeFunc's error snapshot. Data produced by
        earlier steps remains an explicit dependency rather than constructor state.
        """
        functions = [
            PipeFunc(self.timings.wrap("split", self.split), output_name="split"),
            PipeFunc(
                self.timings.wrap("preprocess", self.preprocess),
                output_name="preprocess_result",
            ),
            PipeFunc(
                self.timings.wrap("build_loaders", self.dataloaders),
                output_name="dataloaders",
            ),
            PipeFunc(
                self.timings.wrap("train", self.train), output_name="train_result"
            ),
        ]
        if self.overfit:
            result = Pipeline([*functions]).run(
                "train_result", kwargs={"df": df, "random_seed": self.random_seed}
            )
            print(
                f"[overfit] Memorization run completed; checkpoint: {result.checkpoint_path}",
                flush=True,
            )
            return str(result.checkpoint_path)
        pipeline = Pipeline(
            [
                *functions,
                PipeFunc(self.evaluate, output_name="evaluation_result"),
                PipeFunc(
                    self.timings.wrap("publish", self.publish), output_name="model_id"
                ),
            ]
        )
        return pipeline.run(
            "model_id", kwargs={"df": df, "random_seed": self.random_seed}
        )
