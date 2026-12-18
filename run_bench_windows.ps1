$variants = "V0","V1","V2","V3","V4","V5","T1_d8","T1_d12","T1_d16","T1_d20","T2_d8","T2_d12","T2_d16","T2_d20","T3_d8","T3_d12","T3_d16","T3_d20","C1_0.80","C1_0.90","C1_0.95"
foreach ($v in $variants) {
    Write-Host "=== $v"
    python bench.py --variant $v
}

python stress.py --variant V0
python stress.py --variant V5

python make_report.py
pytest -q tests
