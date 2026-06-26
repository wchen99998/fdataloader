use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn validate_spectrum_shape(
    shape: &[usize],
    dataset_name: &str,
) -> PyResult<(usize, usize, usize)> {
    if shape.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} must be 3-D (rows, channels, peaks), got shape {shape:?}"
        )));
    }
    if shape[1] == 0 || shape[2] == 0 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} has invalid empty channel/peak dimensions: {shape:?}"
        )));
    }
    Ok((shape[0], shape[1], shape[2]))
}

pub(crate) fn validate_precursor_shape(
    shape: &[usize],
    expected_len: usize,
    dataset_name: &str,
) -> PyResult<()> {
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} must be 1-D (rows,), got shape {shape:?}"
        )));
    }
    if shape[0] != expected_len {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} length {} does not match spectrum length {expected_len}",
            shape[0]
        )));
    }
    Ok(())
}
pub(crate) fn visit_datasets(
    group: &hdf5::Group,
    prefix: &str,
    out: &mut Vec<String>,
) -> hdf5::Result<()> {
    for name in group.member_names()? {
        let full_name = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        if group.dataset(&name).is_ok() {
            out.push(full_name);
        } else if let Ok(child) = group.group(&name) {
            visit_datasets(&child, &full_name, out)?;
        }
    }
    Ok(())
}
