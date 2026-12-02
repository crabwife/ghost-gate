PYTHON ?= python3
PROFILE ?= balanced_pilot
DATASET ?= e001
CORES ?= 2
EVAL_PARTS ?= $(CORES)
TASKS = a_import b_prepare c_validate d_baselines e_design f_train g_evaluate h_synthetic i_analyze
export PROFILE DATASET CORES EVAL_PARTS

.PHONY: all prepare $(TASKS)
all: i_analyze
prepare: e_design
b_prepare: a_import
d_baselines: b_prepare c_validate
e_design: d_baselines
f_train: e_design
g_evaluate: f_train
h_synthetic: c_validate
i_analyze: g_evaluate h_synthetic

$(TASKS):
	$(PYTHON) common.py $@

.PHONY: hbr-control
hbr-control: DATASET=hbr
hbr-control: prepare
	$(PYTHON) common.py f_train hbr_sensitivity
