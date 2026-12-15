.PHONY: test calibrate agreement bootstrap verify

test:
	python3 -m unittest discover -s tests -v

calibrate:
	python3 -m brtax_ir.calibrate

agreement:
	python3 -m brtax_ir.agreement

bootstrap:
	python3 -m brtax_ir.bootstrap --replicates 1000 --seed 42

verify:
	python3 -m brtax_ir.verify
