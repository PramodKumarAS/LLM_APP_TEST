from deepeval.test_case import ConversationalTestCase,Turn
from deepeval.evaluate import evaluate
from deepeval.metrics import RoleAdherenceMetric

from app.chat.chat_service import ask_chat

input_1 = "How many leave days do employees get?"
negative_ouptput = "Python is a programming langauge"

test_case = ConversationalTestCase(
    chatbot_role="""
        You are an HR Assistant.

        Only answer questions related to:
        - Leave policy
        - Insurance policy
        - Work from home policy
        """,

    turns=[
        Turn(
            role="user",
            content=input_1
        ),
        Turn(
            role="assistant",
            content=ask_chat(input_1)
        )
    ]
)

evaluate(test_cases=[test_case],metrics=[RoleAdherenceMetric()])


# ✅ RoleAdherenceMetric - Did the assistant stay within its assigned role?