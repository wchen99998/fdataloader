use pyo3::prelude::*;

mod error;
mod reader;
mod schema;
mod sharding;

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<reader::Hdf5SpectraReader>()?;
    m.add_class::<reader::Hdf5SpectraShardReader>()?;
    m.add_function(wrap_pyfunction!(reader::inspect_file, m)?)?;
    m.add_function(wrap_pyfunction!(reader::list_datasets, m)?)?;
    m.add_function(wrap_pyfunction!(sharding::shard_hdf5_stratified, m)?)?;
    Ok(())
}
