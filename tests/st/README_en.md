# ST Test Guide

## Overview

This directory contains the system test (ST) cases of MindSpeed-LLM, which are used to verify the training performance and stability of models.

## Test Structure

- `shell_scripts/`: contains test scripts for various models and configurations
- `baseline_results/`: contains test baseline results for performance comparison
- `test_st.py`: pytest test file for dynamically executing tests

## How to Use

### Running Tests with pytest

1. Ensure that all dependencies are installed:

   ```bash
   pip install -r ../../requirements.txt
   ```

2. Run all tests:

   ```bash
   cd ../../
   python -m pytest tests/st/test_st.py -v
   ```

   Stop the tests when a failed case is encountered:

   ```bash
   cd ../../
   python -m pytest tests/st/test_st.py -v -x
   ```

3. Run a specific test:

   ```bash
   python -m pytest tests/st/test_st.py::test_st_script -k "llama2" -v
   ```

### Test Flow

1. The test framework automatically discovers and runs all `.sh` scripts in the `shell_scripts/` directory
2. Runs each script and captures the output
3. Compares the output with the baseline results in the `baseline_results/` directory
4. Verifies whether the performance metrics are within the allowed error range

### Test Metrics

The test framework supports comparing the following metrics:

- Language model loss (lm loss)
- Gradient norm (grad norm)
- Throughput
- Execution time (time info)
- Memory usage (memo info)

## Precautions

1. Tests must run in a supported hardware environment
2. On the first run, some operators are pre-compiled, which may take some time
3. Test results are affected by the hardware configuration and system load
4. To update the baseline results, modify the corresponding files in the `baseline_results/` directory
