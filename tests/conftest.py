import os

# Tests run in parallel processes: one torch thread each. Must be set before torch is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
