"""
The stored format of a generation's capture (STORAGE_PLAN.md): written where the capture is made
(the GPU workers, or this process in local mode) and read by the backend, so one codec and one
CPU test cover both sides. codec.py is the format; capture.py packs a forward pass into it and
hands the parts to their sink.
"""
