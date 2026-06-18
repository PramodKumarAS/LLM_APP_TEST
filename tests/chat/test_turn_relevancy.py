from deepeval.dataset import EvaluationDataset
from deepeval.test_case import ConversationalTestCase,Turn
from deepeval.metrics import TurnRelevancyMetric
from deepeval.evaluate import evaluate

from app.chat.chat_service import ask_chat

dataset = EvaluationDataset()
dataset.pull(alias="chat_regression_data")
# print(dataset.goldens[0].turns)

test_cases = []

for golden in dataset._conversational_goldens:

    response=ask_chat("What is my favorite city?")

    turns = list(golden.turns)

    turns.append(Turn(
        role="assistant",
        content=response
    ))

    test_case = ConversationalTestCase(
        turns=turns
    )

    test_cases.append(test_case)


evaluate(test_cases=test_cases,metrics=[TurnRelevancyMetric()])

# ✅ TurnRelevancyMetric -  Did each response answer the user's turn?