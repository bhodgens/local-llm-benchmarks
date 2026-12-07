import sys
sys.path.insert(0, "/home/caimlas/llm-benchmarks/scripts")
from ws29_drive import run_cell
name = sys.argv[1]
run_cell(name, 2, True, 6, [("long_1",2048),("long_2",1024),("short_1",512)])
print("CELL DONE", flush=True)
