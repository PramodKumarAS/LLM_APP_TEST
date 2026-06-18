from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.metrics import ContextualPrecisionMetric

from rag.retriever import retrieve_context

dataset = EvaluationDataset()
dataset.pull(alias="rag_regression_data")

test_cases = []

for golden in dataset.goldens:
    test_cases.append(
        LLMTestCase(
            input=golden.input,
            expected_output=golden.expected_output,
            context=golden.context,
            retrieval_context=[retrieve_context(golden.input)]
        )
    )

evaluate(test_cases=test_cases,metrics=[ContextualPrecisionMetric()])

# Contextual Precision - How much retrieved context is useful?
