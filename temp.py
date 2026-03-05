import json
import re

with open("formatted.json") as f:
    data = json.load(f)

for task in data:
    if "file_upload" in task:
        task["file_upload"] = re.sub(r'^[a-f0-9]{8}-', '', task["file_upload"])

with open("formatted_clean.json", "w") as f:
    json.dump(data, f, indent=2)

print("JSON cleaned")