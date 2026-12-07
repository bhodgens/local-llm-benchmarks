import sys
sys.path.insert(0, "/home/caimlas/llm-benchmarks/scripts")
from ws29_drive import run_cell
run_cell("E5-postfix-rawloop-T2-long", 2, True, 6,
         [("long_1",2048),("long_2",2048),("long_3",2048),("long_4",2048)])
print("CELL DONE", flush=True)
