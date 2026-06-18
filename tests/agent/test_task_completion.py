from deepeval.metrics import TaskCompletionMetric
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate

from agent.agent_service import ask_agent

question = "What is Tesla stock price?"

result = ask_agent(question)

test_case = LLMTestCase(
    input=question,
    actual_output=result["response"]
)

evaluate(
    test_cases=[test_case],
    metrics=[
        TaskCompletionMetric()
    ]
)