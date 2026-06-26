use crate::error::to_py_runtime_error;
use crate::schema::{validate_precursor_shape, validate_spectrum_shape, visit_datasets};
use hdf5::{Dataset, File};
use ndarray::{s, Array1, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

fn contiguous_runs(sorted_pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    if sorted_pairs.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut pair_start = 0usize;
    let mut run_start = sorted_pairs[0].1;
    let mut previous = run_start;
    for (pos, &(_, index)) in sorted_pairs.iter().enumerate().skip(1) {
        if index == previous + 1 {
            previous = index;
            continue;
        }
        runs.push((pair_start, run_start, previous + 1));
        pair_start = pos;
        run_start = index;
        previous = index;
    }
    runs.push((pair_start, run_start, previous + 1));
    runs
}

fn read_batch_arrays(
    spectrum: &Dataset,
    precursor: &Dataset,
    length: usize,
    channels: usize,
    peaks: usize,
    indices: Vec<usize>,
    sort_reads: bool,
    use_rayon: bool,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let batch_len = indices.len();
    let row_width = channels
        .checked_mul(peaks)
        .ok_or_else(|| PyValueError::new_err("spectrum row is too large"))?;
    let total_width = batch_len
        .checked_mul(row_width)
        .ok_or_else(|| PyValueError::new_err("requested batch is too large"))?;

    for &index in &indices {
        if index >= length {
            return Err(PyIndexError::new_err(format!(
                "index {index} out of range for length {length}"
            )));
        }
    }

    let mut spectra_out = vec![0.0f32; total_width];
    let mut precursor_out = vec![0.0f32; batch_len];
    if batch_len == 0 {
        return Ok((spectra_out, precursor_out));
    }

    let mut pairs: Vec<(usize, usize)> = indices.into_iter().enumerate().collect();
    if sort_reads {
        pairs.sort_unstable_by_key(|&(_, index)| index);
    }

    for (pair_start, row_start, row_end) in contiguous_runs(&pairs) {
        let run_len = row_end - row_start;
        let pair_end = pair_start + run_len;

        let spectra: Array3<f64> = spectrum
            .read_slice(s![row_start..row_end, .., ..])
            .map_err(to_py_runtime_error)?;
        let precursor: Array1<f32> = precursor
            .read_slice(s![row_start..row_end])
            .map_err(to_py_runtime_error)?;

        let spectra_slice = spectra.as_slice_memory_order().ok_or_else(|| {
            PyRuntimeError::new_err("HDF5 spectrum slice was not contiguous in memory order")
        })?;
        let precursor_slice = precursor.as_slice_memory_order().ok_or_else(|| {
            PyRuntimeError::new_err("HDF5 precursor slice was not contiguous in memory order")
        })?;

        if use_rayon && spectra_slice.len() >= 4096 {
            let mut converted = vec![0.0f32; spectra_slice.len()];
            converted
                .par_iter_mut()
                .zip(spectra_slice.par_iter())
                .for_each(|(dst, src)| *dst = *src as f32);
            for (local_pos, &(original_pos, _)) in pairs[pair_start..pair_end].iter().enumerate() {
                let src_start = local_pos * row_width;
                let dst_start = original_pos * row_width;
                spectra_out[dst_start..dst_start + row_width]
                    .copy_from_slice(&converted[src_start..src_start + row_width]);
                precursor_out[original_pos] = precursor_slice[local_pos];
            }
        } else {
            for (local_pos, &(original_pos, _)) in pairs[pair_start..pair_end].iter().enumerate() {
                let src_start = local_pos * row_width;
                let dst_start = original_pos * row_width;
                for offset in 0..row_width {
                    spectra_out[dst_start + offset] = spectra_slice[src_start + offset] as f32;
                }
                precursor_out[original_pos] = precursor_slice[local_pos];
            }
        }
    }

    Ok((spectra_out, precursor_out))
}

#[pyclass(unsendable)]
pub struct Hdf5SpectraReader {
    path: String,
    spectrum_dataset_name: String,
    precursor_dataset_name: String,
    _file: File,
    spectrum: Dataset,
    precursor: Dataset,
    length: usize,
    channels: usize,
    peaks: usize,
    spectrum_chunk: Option<Vec<usize>>,
    precursor_chunk: Option<Vec<usize>>,
}

#[pyclass(unsendable)]
pub struct Hdf5SpectraShardReader {
    paths: Vec<String>,
    spectrum_dataset_name: String,
    precursor_dataset_name: String,
    _files: Vec<File>,
    spectra: Vec<Dataset>,
    precursors: Vec<Dataset>,
    starts: Vec<usize>,
    lengths: Vec<usize>,
    channels: usize,
    peaks: usize,
    spectrum_chunks: Vec<Option<Vec<usize>>>,
    precursor_chunks: Vec<Option<Vec<usize>>>,
    length: usize,
}

#[pyfunction]
#[pyo3(signature = (path, spectrum_dataset="spectrum", precursor_dataset="precursor_mz"))]
pub fn inspect_file<'py>(
    py: Python<'py>,
    path: String,
    spectrum_dataset: &str,
    precursor_dataset: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let reader = Hdf5SpectraReader::new(path, spectrum_dataset, precursor_dataset)?;
    reader.info(py)
}

#[pyfunction]
pub fn list_datasets<'py>(py: Python<'py>, path: String) -> PyResult<Bound<'py, PyList>> {
    let file = File::open(&path).map_err(to_py_runtime_error)?;
    let mut names = Vec::new();
    visit_datasets(&file, "", &mut names).map_err(to_py_runtime_error)?;
    names.sort();
    Ok(PyList::new(py, names)?)
}

#[pymethods]
impl Hdf5SpectraReader {
    #[new]
    #[pyo3(signature = (path, spectrum_dataset="spectrum", precursor_dataset="precursor_mz"))]
    fn new(path: String, spectrum_dataset: &str, precursor_dataset: &str) -> PyResult<Self> {
        let file = File::open(&path).map_err(to_py_runtime_error)?;
        let spectrum = file
            .dataset(spectrum_dataset)
            .map_err(to_py_runtime_error)?;
        let precursor = file
            .dataset(precursor_dataset)
            .map_err(to_py_runtime_error)?;

        let spectrum_shape = spectrum.shape();
        let (length, channels, peaks) = validate_spectrum_shape(&spectrum_shape, spectrum_dataset)?;
        validate_precursor_shape(&precursor.shape(), length, precursor_dataset)?;
        let spectrum_chunk = spectrum.chunk();
        let precursor_chunk = precursor.chunk();

        Ok(Self {
            path,
            spectrum_dataset_name: spectrum_dataset.to_string(),
            precursor_dataset_name: precursor_dataset.to_string(),
            _file: file,
            spectrum,
            precursor,
            length,
            channels,
            peaks,
            spectrum_chunk,
            precursor_chunk,
        })
    }

    fn __len__(&self) -> usize {
        self.length
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn spectrum_dataset(&self) -> &str {
        &self.spectrum_dataset_name
    }

    #[getter]
    fn precursor_dataset(&self) -> &str {
        &self.precursor_dataset_name
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.length, self.channels, self.peaks)
    }

    #[getter]
    fn chunk_rows(&self) -> usize {
        self.spectrum_chunk
            .as_ref()
            .and_then(|chunk| chunk.first().copied())
            .unwrap_or(1)
            .max(1)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("path", &self.path)?;
        info.set_item("spectrum_dataset", &self.spectrum_dataset_name)?;
        info.set_item("precursor_dataset", &self.precursor_dataset_name)?;
        info.set_item("length", self.length)?;
        info.set_item("channels", self.channels)?;
        info.set_item("peaks", self.peaks)?;
        info.set_item("shape", (self.length, self.channels, self.peaks))?;
        info.set_item("spectrum_chunk", self.spectrum_chunk.clone())?;
        info.set_item("precursor_chunk", self.precursor_chunk.clone())?;
        Ok(info)
    }

    #[pyo3(signature = (index))]
    fn read_row<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        self.read_batch(py, vec![index], true, true)
    }

    #[pyo3(signature = (indices, sort_reads=true, use_rayon=true))]
    fn read_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        sort_reads: bool,
        use_rayon: bool,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        let batch_len = indices.len();
        let (spectra_out, precursor_out) = read_batch_arrays(
            &self.spectrum,
            &self.precursor,
            self.length,
            self.channels,
            self.peaks,
            indices,
            sort_reads,
            use_rayon,
        )?;

        let spectra =
            spectra_out
                .into_pyarray(py)
                .reshape([batch_len, self.channels, self.peaks])?;
        let precursor = precursor_out.into_pyarray(py);
        Ok((spectra, precursor))
    }
}

#[pymethods]
impl Hdf5SpectraShardReader {
    #[new]
    #[pyo3(signature = (paths, spectrum_dataset="spectrum", precursor_dataset="precursor_mz"))]
    fn new(paths: Vec<String>, spectrum_dataset: &str, precursor_dataset: &str) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err(
                "at least one HDF5 shard path is required",
            ));
        }

        let mut files = Vec::with_capacity(paths.len());
        let mut spectra = Vec::with_capacity(paths.len());
        let mut precursors = Vec::with_capacity(paths.len());
        let mut starts = Vec::with_capacity(paths.len());
        let mut lengths = Vec::with_capacity(paths.len());
        let mut spectrum_chunks = Vec::with_capacity(paths.len());
        let mut precursor_chunks = Vec::with_capacity(paths.len());
        let mut total_length = 0usize;
        let mut channels: Option<usize> = None;
        let mut peaks: Option<usize> = None;

        for path in &paths {
            let file = File::open(path).map_err(to_py_runtime_error)?;
            let spectrum = file
                .dataset(spectrum_dataset)
                .map_err(to_py_runtime_error)?;
            let precursor = file
                .dataset(precursor_dataset)
                .map_err(to_py_runtime_error)?;
            let (length, shard_channels, shard_peaks) =
                validate_spectrum_shape(&spectrum.shape(), spectrum_dataset)?;
            validate_precursor_shape(&precursor.shape(), length, precursor_dataset)?;

            if let (Some(expected_channels), Some(expected_peaks)) = (channels, peaks) {
                if shard_channels != expected_channels || shard_peaks != expected_peaks {
                    return Err(PyValueError::new_err(format!(
                        "all shards must have the same spectrum channel/peak shape; {path:?} has ({shard_channels}, {shard_peaks}), expected ({expected_channels}, {expected_peaks})"
                    )));
                }
            } else {
                channels = Some(shard_channels);
                peaks = Some(shard_peaks);
            }

            starts.push(total_length);
            total_length = total_length
                .checked_add(length)
                .ok_or_else(|| PyValueError::new_err("total shard length overflowed"))?;
            lengths.push(length);
            spectrum_chunks.push(spectrum.chunk());
            precursor_chunks.push(precursor.chunk());
            files.push(file);
            spectra.push(spectrum);
            precursors.push(precursor);
        }

        Ok(Self {
            paths,
            spectrum_dataset_name: spectrum_dataset.to_string(),
            precursor_dataset_name: precursor_dataset.to_string(),
            _files: files,
            spectra,
            precursors,
            starts,
            lengths,
            channels: channels.unwrap_or(0),
            peaks: peaks.unwrap_or(0),
            spectrum_chunks,
            precursor_chunks,
            length: total_length,
        })
    }

    fn __len__(&self) -> usize {
        self.length
    }

    #[getter]
    fn paths(&self) -> Vec<String> {
        self.paths.clone()
    }

    #[getter]
    fn spectrum_dataset(&self) -> &str {
        &self.spectrum_dataset_name
    }

    #[getter]
    fn precursor_dataset(&self) -> &str {
        &self.precursor_dataset_name
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.length, self.channels, self.peaks)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("paths", self.paths.clone())?;
        info.set_item("spectrum_dataset", &self.spectrum_dataset_name)?;
        info.set_item("precursor_dataset", &self.precursor_dataset_name)?;
        info.set_item("length", self.length)?;
        info.set_item("channels", self.channels)?;
        info.set_item("peaks", self.peaks)?;
        info.set_item("shape", (self.length, self.channels, self.peaks))?;
        info.set_item("starts", self.starts.clone())?;
        info.set_item("lengths", self.lengths.clone())?;
        info.set_item("spectrum_chunks", self.spectrum_chunks.clone())?;
        info.set_item("precursor_chunks", self.precursor_chunks.clone())?;
        Ok(info)
    }

    fn sampler_segments(&self) -> Vec<(usize, usize, usize)> {
        self.starts
            .iter()
            .zip(self.lengths.iter())
            .zip(self.spectrum_chunks.iter())
            .map(|((&start, &length), chunk)| {
                let chunk_rows = chunk
                    .as_ref()
                    .and_then(|value| value.first().copied())
                    .unwrap_or(1)
                    .max(1);
                (start, length, chunk_rows)
            })
            .collect()
    }

    #[pyo3(signature = (indices, sort_reads=true, use_rayon=true))]
    fn read_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        sort_reads: bool,
        use_rayon: bool,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        let batch_len = indices.len();
        let row_width = self
            .channels
            .checked_mul(self.peaks)
            .ok_or_else(|| PyValueError::new_err("spectrum row is too large"))?;
        let total_width = batch_len
            .checked_mul(row_width)
            .ok_or_else(|| PyValueError::new_err("requested batch is too large"))?;

        let mut grouped_indices = vec![Vec::<usize>::new(); self.paths.len()];
        let mut grouped_positions = vec![Vec::<usize>::new(); self.paths.len()];
        for (position, &index) in indices.iter().enumerate() {
            let (shard_id, local_index) = self.locate(index)?;
            grouped_positions[shard_id].push(position);
            grouped_indices[shard_id].push(local_index);
        }

        let mut spectra_out = vec![0.0f32; total_width];
        let mut precursor_out = vec![0.0f32; batch_len];
        for shard_id in 0..grouped_indices.len() {
            if grouped_indices[shard_id].is_empty() {
                continue;
            }
            let (shard_spectra, shard_precursor) = read_batch_arrays(
                &self.spectra[shard_id],
                &self.precursors[shard_id],
                self.lengths[shard_id],
                self.channels,
                self.peaks,
                std::mem::take(&mut grouped_indices[shard_id]),
                sort_reads,
                use_rayon,
            )?;
            for (local_position, &global_position) in grouped_positions[shard_id].iter().enumerate()
            {
                let src_start = local_position * row_width;
                let dst_start = global_position * row_width;
                spectra_out[dst_start..dst_start + row_width]
                    .copy_from_slice(&shard_spectra[src_start..src_start + row_width]);
                precursor_out[global_position] = shard_precursor[local_position];
            }
        }

        let spectra =
            spectra_out
                .into_pyarray(py)
                .reshape([batch_len, self.channels, self.peaks])?;
        let precursor = precursor_out.into_pyarray(py);
        Ok((spectra, precursor))
    }
}

impl Hdf5SpectraShardReader {
    fn locate(&self, index: usize) -> PyResult<(usize, usize)> {
        if index >= self.length {
            return Err(PyIndexError::new_err(format!(
                "index {index} out of range for length {}",
                self.length
            )));
        }
        let shard_id = self.starts.partition_point(|&start| start <= index) - 1;
        Ok((shard_id, index - self.starts[shard_id]))
    }
}
