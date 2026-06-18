from deepeval.test_case import LLMTestCase
from deepeval.dataset import EvaluationDataset,Golden

dataset = EvaluationDataset()

dataset.add_golden(
    Golden(
        input="Who gets health insurance?",
        expected_output="Employees become eligible for health insurance after 90 days of employment.",
        context=[
            "Employees become eligible for health insurance after 90 days of employment. Coverage includes spouse and children."
        ]
    )
)

dataset.push(alias="rag_regression_data")
print("RAG Goldens pushed")