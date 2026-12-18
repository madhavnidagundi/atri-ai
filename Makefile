all:
	bash run_all.sh

test:
	pytest -q tests

report:
	python make_report.py
