from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams,LLMTestCase

from app.chat.chat_service import ask_chat

technical_accuracy_metric = GEval(
    name="Technical Accuracy",
    criteria="""
    Evaluate whether the response is
    technically accurate.

    Check:
    - Technical concepts are correct
    - No misinformation
    - Terminology is used correctly
    - Explanation aligns with industry standards
    """,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT
    ]
)

test_case = LLMTestCase(
    input="What is Selenium?",
    actual_output=ask_chat("What is Selenium?"),
)

technical_accuracy_metric.measure(test_case)

print(technical_accuracy_metric.score)
print(technical_accuracy_metric.reason)


# ✅ Technical Accuracy (GEval) - Custom Metric