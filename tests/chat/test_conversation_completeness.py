from deepeval.test_case import ConversationalTestCase,Turn
from deepeval.metrics import ConversationCompletenessMetric
from deepeval.evaluate import evaluate

from app.chat.chat_service import ask_chat

test_case = ConversationalTestCase(
    turns=[
        Turn(
            role="user",
            content="I want to visit Mysore this weekend."
        ),

        Turn(
            role="assistant",
            content=ask_chat("I want to visit Mysore this weekend.")
        ),

        Turn(
            role="user",
            content="Which place should I visit first?"
        ),

        Turn(
            role="assistant",
            content=ask_chat("Which place should I visit first?")
        )
    ]
)

evaluate(test_cases=[test_case],metrics=[ConversationCompletenessMetric()])


# ✅ ConversationCompletenessMetric - Did the assistant help the user achieve their goal?