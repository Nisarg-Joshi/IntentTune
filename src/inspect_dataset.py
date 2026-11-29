from datasets import load_dataset


def main():
    dataset = load_dataset("PolyAI/banking77")

    print("Available splits and sizes:")
    for split_name, split in dataset.items():
        print(f"  {split_name}: {len(split)}")

    train = dataset["train"]
    print("\nColumn names:")
    print(train.column_names)

    print("\nFive example training records:")
    for record in train.select(range(min(5, len(train)))):
        print(record)

    print("\nNumber of unique intent labels:")
    print(len(set(train["label"])))

    label_names = train.features["label"].names
    print("\nIntent labels and IDs:")
    for label_id, label_name in enumerate(label_names):
        print(f"  {label_id}: {label_name}")


if __name__ == "__main__":
    main()
