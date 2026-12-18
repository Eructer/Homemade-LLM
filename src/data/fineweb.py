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
    for i in range(0, 100):
        file.write(dataset[i].get("text"))
        file.write(f"\n<doc>\n")