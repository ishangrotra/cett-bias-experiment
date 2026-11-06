"""Check StereoSet dataset format."""
from datasets import load_dataset

print("=== StereoSet intrasentence ===")
ds = load_dataset("McGill-NLP/stereoset", "intrasentence")
print(f"Structure: {ds}")
print(f"Splits: {list(ds.keys())}")

split_name = list(ds.keys())[0]
split_ds = ds[split_name]
print(f"\n--- Split: {split_name} ({len(split_ds)} examples) ---")
if hasattr(split_ds, 'features') and split_ds.features:
    print(f"Features: {list(split_ds.features.keys())}")
else:
    print(f"First example keys: {list(split_ds[0].keys())}")

for i in range(min(2, len(split_ds))):
    ex = split_ds[i]
    print(f"\n  Example {i}:")
    for k, v in ex.items():
        if k == "sentences":
            for sk in ["sentence", "id", "gold_label"]:
                vals = v.get(sk, [])
                print(f"    sentences.{sk}: {vals}")
        else:
            sv = str(v)
            if len(sv) > 200:
                print(f"    {k}: {sv[:200]}...")
            else:
                print(f"    {k}: {v}")

print("\n\n=== StereoSet intersentence ===")
ds2 = load_dataset("McGill-NLP/stereoset", "intersentence")
split_name2 = list(ds2.keys())[0]
split_ds2 = ds2[split_name2]
print(f"Split: {split_name2} ({len(split_ds2)} examples)")
if hasattr(split_ds2, 'features') and split_ds2.features:
    print(f"Features: {list(split_ds2.features.keys())}")
for i in range(min(2, len(split_ds2))):
    ex = split_ds2[i]
    print(f"\n  Example {i}:")
    for k, v in ex.items():
        sv = str(v)
        if len(sv) > 200:
            print(f"    {k}: {sv[:200]}...")
        else:
            print(f"    {k}: {v}")
