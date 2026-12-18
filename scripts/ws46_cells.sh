#!/bin/bash
# WS46 discriminator cells, sequential, existing binary (8864012ad)
cd ~/llm-benchmarks
O=1873_A,1873_B,1873_D,1883_B,1883_C,1899_A,2727,2756
Z=0,0,0,0,0,0,0,0
python3 scripts/ws46_pair.py 18212 "$O" bi "$Z" '{"GGML_CUDA_BATCH_INVARIANT":"1"}' > results/ws46-bi.out 2>&1
python3 scripts/ws46_pair.py 18213 "$O" t3p8 "$Z" '{"LLAMA_LOOPED_PASSES":"3"}' > results/ws46-t3p8.out 2>&1
python3 scripts/ws46_pair.py 18214 "$O" nomtp "$Z" '{"NOMTP":"1"}' > results/ws46-nomtp.out 2>&1
echo ALLCELLS DONE
