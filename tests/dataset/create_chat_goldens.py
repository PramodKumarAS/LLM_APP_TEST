from deepeval.dataset import EvaluationDataset,ConversationalGolden

# Add goldens here
goldens = [
    ConversationalGolden(
        scenario="Knowledge Retention",
        turns=[
            {"role": "user", "content": "My favorite city is Mysore."},
            {"role": "assistant", "content": "Okay, your favorite city is Mysore."},
            {"role": "user", "content": "What is my favorite city?"}
        ]
    )   
]

dataset = EvaluationDataset(goldens=goldens)

dataset.push(
    alias="chat_regression_data"
)

print("Chat Goldens pushed")