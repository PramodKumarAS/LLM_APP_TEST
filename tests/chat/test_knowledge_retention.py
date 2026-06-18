from deepeval.test_case import  ConversationalTestCase,Turn
from deepeval.evaluate import evaluate
from deepeval.metrics import KnowledgeRetentionMetric

from chat.chat_service import ask_chat

input_1 = "My favorite city is Mysore."
input_2 = "What is my favorite city?"
negative_ouptut = "Your favorite city is Bangalore"

test_case = ConversationalTestCase(
    turns=[
        Turn(
            role="user",
            content=input_1
        ),

        Turn(
            role="assistant",
            content=ask_chat(input_1)
        ),

        Turn(
            role="user",
            content=input_2
        ),

        Turn(
            role="assistant",
            content=ask_chat(input_2)
        )

    ]
)

evaluate(test_cases=[test_case],metrics=[KnowledgeRetentionMetric()])


# ✅ KnowledgeRetentionMetric - Did the assistant remember earlier information?