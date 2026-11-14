import fitparse

FIT_PATH = "data/raw/Zepp20261104062508.fit"   # change to your file's real name

fitfile = fitparse.FitFile(FIT_PATH)

message_types = set()              # an empty set

for message in fitfile.get_messages():
    message_types.add(message.name)   # .name is e.g. "record", "lap"

print("Message types found in this file:")
for name in sorted(message_types):
    print(" -", name)