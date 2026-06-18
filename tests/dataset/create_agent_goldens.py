from deepeval.dataset import EvaluationDataset, Golden

dataset = EvaluationDataset()

dataset.add_golden(
    Golden(
        input="What's the weather in Bangalore?",
        expected_output="The agent should provide weather information for Bangalore."
    )
)

dataset.push(alias="agent_regression_data")
print("Agent golden pushed")