#!/bin/bash
set -e

python optim.py
python train_teacher.py

python train_student.py --run V2
python train_student.py --run O2
python train_student.py --run O3
python train_student.py --run V3

python prune.py
python export.py
python quantize.py
python tree_mimic.py

docker build -t atri-edge:latest .
docker images atri-edge:latest

for v in V0 V1 V2 V3 V4 V5 \
         T1_d8 T1_d12 T1_d16 T1_d20 \
         T2_d8 T2_d12 T2_d16 T2_d20 \
         T3_d8 T3_d12 T3_d16 T3_d20 \
         C1_0.80 C1_0.90 C1_0.95
do
  docker run --rm --memory=512m --memory-swap=512m --cpus=1 \
    -v $(pwd)/models:/models atri-edge:latest python bench.py --variant $v
done

python stress.py --variant V0
python stress.py --variant V5

python make_report.py
pytest -q tests
