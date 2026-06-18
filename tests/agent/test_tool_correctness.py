from deepeval.test_case import LLMTestCase,ToolCall
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.evaluate import evaluate

from app.agent.agent_service import ask_agent

result = ask_agent("what is Tesla stock price?")

test_case = LLMTestCase(
    input="What is Tesla stock price?",
    tools_called=[
        ToolCall(
            name=result["tool_used"],
            input_parameters={
                "symbol":result["decision"]["symbol"]
            }
        )
    ],

    expected_tools=[
        ToolCall(
            name='stock'
        )
    ]
)

evaluate(test_cases=[test_case],metrics=[ToolCorrectnessMetric()])