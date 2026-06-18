from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.dataset import EvaluationDataset,Golden

from app.rag.rag_service import ask_rag
from app.rag.retriever import retrieve_context

dataset = EvaluationDataset()

dataset.pull(alias="rag_regression_data")

test_cases = []

for golden in dataset.goldens:
    
    test_cases.append(
        LLMTestCase(
                input=golden.input,
                actual_output=ask_rag(golden.input),
        )
    )


evaluate(test_cases=test_cases,metrics=[AnswerRelevancyMetric()])

# Answer Relevancy - Question ↔ Answer