use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

pub(crate) fn to_py_runtime_error(err: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}
