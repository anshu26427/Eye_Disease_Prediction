import os

dataset = "dataset"

print("Dataset exists:", os.path.exists(dataset))

print("\nFolders:")

for folder in os.listdir(dataset):
    path = os.path.join(dataset, folder)

    print("\n", folder)

    if os.path.isdir(path):
        files = os.listdir(path)

        print("Number of files:", len(files))

        print("First 5 files:", files[:5])