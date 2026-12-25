from datasets import load_dataset, load_from_disk

# dataset = load_dataset(
#     "HuggingFaceFW/fineweb",
#     name="sample-10BT",
#     split="train",
# )

# dataset.save_to_disk("./fineweb-10bt")

dataset = load_from_disk("./fineweb-10bt")

# Create plain txt with documents separated by <doc> used in training
with open("src/data/test.txt", "w") as file:
    # Dataset length 14,868,862
    max_len = 14_000_000
    for j in range(0, max_len):
        file.write(dataset[j].get("text"))
        if j < i:
            file.write(f"\n<doc>\n")