from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams,LLMTestCase
from deepeval.evaluate import evaluate

from app.agent.agent_service import ask_agent

tool_argument_metric = GEval(
    name="Tool Argument Accuracy",

    criteria="""
    Compare the expected tool arguments
    with the actual tool arguments.

    Determine whether the extracted arguments
    accurately represent the user's request.

    Examples:

    Tesla stock -> TSLA

    Bangalore weather -> Bangalore

    25 * 40 -> 25*40

    Score low if arguments are missing,
    incorrect, or refer to a different entity.
    """,

    evaluation_params=[
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT
    ]
)

result = ask_agent("What is the Stock price of Tesla?")

test_case = LLMTestCase(
    input="What is the Stock price of Tesla?",
    expected_output="""
    {
        "tool":"stock",
        "symbol":"TSLA"
    }
    """,
    actual_output=str(result["decision"])
)

evaluate(test_cases=[test_case],metrics=[tool_argument_metric])