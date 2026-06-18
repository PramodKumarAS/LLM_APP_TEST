from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.metrics import AnswerRelevancyMetric

from app.agent.agent_service import ask_agent

dataset = EvaluationDataset()
dataset.pull(alias="agent_regression_data")

test_cases = []

for golden in dataset.goldens:
    test_cases.append(
        LLMTestCase(
            input=golden.input,
            actual_output=ask_agent(golden.input)["response"]
        )
    )

evaluate(test_cases=test_cases,metrics=[AnswerRelevancyMetric()])