from datasets import load_dataset

dataset = load_dataset(
    "HuggingFaceFW/fineweb",
    name="sample-10BT",
    split="train",
)

dataset.save_to_disk("./fineweb-10bt")

# dataset = load_from_disk("./fineweb-10bt")