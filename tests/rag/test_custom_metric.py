from deepeval.metrics import GEval
from deepeval.dataset import EvaluationDataset
from deepeval.evaluate import evaluate
from deepeval.test_case import LLMTestCase,SingleTurnParams

from app.rag.rag_service import ask_rag

correctness_metric = GEval(
    name="Correctness metric",
    criteria="""
    Determine whether the actual output correctly answers
    the question and is semantically equivalent to the
    expected output.
    """,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT
    ]
)

dataset = EvaluationDataset()
dataset.pull(alias="rag_regression_data")

test_cases = []

for golden in dataset.goldens:
    test_cases.append(
        LLMTestCase(
            input=golden.input,
            expected_output=golden.expected_output,
            actual_output=ask_rag(golden.input)
        )
    )

evaluate(test_cases=test_cases,metrics=[correctness_metric])