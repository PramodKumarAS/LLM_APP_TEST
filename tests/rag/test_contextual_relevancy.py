from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.evaluate import evaluate

from rag.retriever import retrieve_context

dataset = EvaluationDataset()
dataset.pull(alias="rag_regression_data")

test_cases=[]

for golden in dataset.goldens:
    test_cases.append(
        LLMTestCase(
            input=golden.input,
            retrieval_context=[
                retrieve_context(golden.input)
            ]
        )
    )

evaluate(test_cases=test_cases,metrics=[ContextualRelevancyMetric()])

# Contextual Relevancy - Question ↔ Retrieved Context
