import json

input_json = "transforms.json"
output_json = "transforms_jpg.json"

with open(input_json, "r") as f:
    transforms = json.load(f)

for frame in transforms["frames"]:
    frame["file_path"] = frame["file_path"].replace(".png", ".jpg")

with open(output_json, "w") as f:
    json.dump(transforms, f, indent=2)

print(f"Saved updated transforms to {output_json}")