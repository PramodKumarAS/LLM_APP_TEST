from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric
from deepeval.evaluate import evaluate

from app.rag.rag_service import ask_rag
from app.rag.retriever import retrieve_context

dataset = EvaluationDataset()
dataset.pull("rag_regression_data")

test_cases = []

for golden in dataset.goldens:
    test_cases.append(
        LLMTestCase(
            input = golden.input,
            actual_output=ask_rag(golden.input),
            retrieval_context=[retrieve_context(golden.input)]
        )
    )

evaluate(test_cases=test_cases,metrics=[FaithfulnessMetric()])

# Faithfulness - Answer ↔ Retrieved Context