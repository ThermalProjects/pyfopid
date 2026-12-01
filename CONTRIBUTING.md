# Contributing to pyfopid

Thank you for your interest in pyfopid. Bug reports, questions, documentation
fixes and code contributions are welcome.

## Reporting a bug or asking a question

Open an issue at <https://github.com/ThermalProjects/pyfopid/issues> and use
the matching template. For a bug, include:

- the pyfopid, Python, NumPy, SciPy and python-control versions;
- a minimal script that reproduces the problem;
- the output you expected and the output you obtained.

If the problem concerns generated C code, also state the target
microcontroller and compiler.

## Development set-up

```bash
git clone https://github.com/ThermalProjects/pyfopid.git
cd pyfopid
python -m pip install -e ".[test]"
python -m pytest
```

All tests must pass before a pull request is merged. The continuous
integration runs the test suite on Linux, Windows and macOS with Python
3.10–3.13.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Add or update tests for any change in behaviour. Numerical code is tested
   against closed-form results or reference data, with tolerances that reflect
   the measured agreement.
4. Update the docstrings, the README and `CHANGELOG.md` when the public API
   or the behaviour changes.
5. Open a pull request and fill in the template.

## Numerical and embedded code

- Changes to the Grünwald–Letnikov operators, the Oustaloup approximation or
  the `FOPID` class must keep the tests against the FOMCON reference data in
  `validation/fomcon/` passing. To regenerate the reference data, run
  `validation/fomcon/generate_reference.m` in MATLAB with FOMCON and commit the
  resulting files in `validation/fomcon/data/`.
- Changes to the C export (`FOPID.to_c_header`) must keep the generated code
  equivalent, sample by sample, to the Python implementation. The tests compile
  the generated header with the host C compiler and compare both outputs.

## Code style

- Follow PEP 8 and use type hints in public functions.
- Write docstrings in NumPy style, with units where they apply.
- Use plain, descriptive names for parameters (for example `memory`, `dt`,
  `d_filter_tau`).

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By
participating, you agree to abide by its terms.
